# Ebola 1995, Section 6.1 of the paper: fits the SEIR model with epic_single_change in the two
# configurations of the paper, EpiC_all and EpiC_q_kn, and saves the fits in
# Real_Data/Ebola/ebola_results.pkl; ebola_plot.ipynb loads them, prints the estimates and draws
# the figure. The thresholds are read from Real_Data/Ebola/mc_thres.pkl, which the threshold
# tuning below writes.

import argparse
import multiprocessing
import os

import numpy as np
import tensorflow as tf

from epic import epic_single_change, SEIR, simulate, PAL

import pandas as pd
import pickle


data = pd.read_csv("Real_Data/Ebola/EBOLA.csv", sep =";")
ebola_I = data["onset"].values
ebola_R = data["death"].values

# Start the count from 1st March (row 54), until 16th July
first_march = 54
T           = np.size(ebola_I) - first_march
# population size
N     = 5364501

y = np.zeros((T, 1, 4, 4))

y[:, 0, 1, 2] = ebola_I[first_march:]
y[:, 0, 2, 3] = ebola_R[first_march:]

Y_change = tf.convert_to_tensor(y, dtype = tf.float32)


#### CONFIGURATIONS
RHO_GRID = list(np.geomspace(0.001, 0.1, 10))

CONFIGURATIONS = {
	# EpiC_all: q_EI, q_IR and p_0E estimated
	"EpiC_all": {
		"parameter_guidance": {
			"p_0E"  : False,
			"p_0I"  : 0.0,
			"p_0R"  : 0.0,
			"q_SE"  : 0.0,
			"q_EI"  : False,
			"q_IR"  : False,
			"gamma" : False,
			"rho"   : False,
			"beta"  : True   # beta is changing
		},
		"pre_tuning_grid": {
			"rho"   : RHO_GRID,
			"p_0E"  : [0.9e-07, 1.9e-07, 3.8e-07],
		},
	},
	# EpiC_q_kn: q_EI, q_IR plugged in, p_0E estimated
	"EpiC_q_kn": {
		"parameter_guidance": {
			"p_0E"  : False,
			"p_0I"  : 0.0,
			"p_0R"  : 0.0,
			"q_SE"  : 0.0,
			"q_EI"  : 0.5,   # posterior means in Whiteley & Rimella (2021), Table 2,
			"q_IR"  : 0.41,  # real data, informative prior
			"gamma" : False,
			"rho"   : False,
			"beta"  : True   # beta is changing
		},
		"pre_tuning_grid": {
			"rho"   : RHO_GRID,
			"p_0E"  : [0.9e-07, 1.9e-07, 3.8e-07],
		},
	},
}

# Optimiser of all fits, of the data and of the null data of the threshold tuning
LEARNING_RATE    = 0.01
N_GRAD_STEPS     = 8000
PRE_TUNING_STEPS = 200


def fit(Y, configuration, thres):
	return epic_single_change(Y,
					N = N,
					Model = SEIR,
					is_prevalence=False,
					parameter_guidance = CONFIGURATIONS[configuration]["parameter_guidance"],
					pre_tuning_grid = CONFIGURATIONS[configuration]["pre_tuning_grid"],
					pre_tuning_steps = PRE_TUNING_STEPS,
					thres = thres,
					likelihood = lambda: PAL(is_prevalence=False, n_grad_steps = N_GRAD_STEPS, optimizer = lambda: tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)))


def fit_data(configuration, thresholds):
	tau, model, cusum, loss, params_history, log_likelihoods = fit(Y_change, configuration, thresholds[configuration])
	return {
		"tau": tau,
		"model": model,
		"cusum": cusum,
		"loss": loss,
		"params_history": params_history,
		"log_likelihoods": log_likelihoods,
		"thres": thresholds[configuration]
	}


#### THRESHOLD TUNING
# A parametric bootstrap under the null hypothesis, with no outside information. The threshold of a
# configuration is the 95%-quantile of the test statistic max(cusum) over N_REPS null data sets,
# each fitted exactly as the real data, as in the simulation study
# (Simulations/compute_thresholds.py). The null data have no change and are simulated, over the same
# T days, from the configuration's own no-change fit to the data (the fit with threshold Inf), so
# each configuration is calibrated on its own null data sets. A null epidemic is redrawn if no
# exposed or infectious individual is left at the end of day SURVIVAL_DAY; replicate i uses seed i,
# and its data set is the first draw alive at that day.

# X_matrix[t] is the state at the end of day t (day 1 = 1 March 1995)
SURVIVAL_DAY = 30

N_REPS      = 100
LEVEL       = 0.95
MAX_REDRAWS = 1000
NULL_RUNS_DIR  = "Real_Data/Ebola/temp_threshold"
NO_CHANGE_FITS = os.path.join(NULL_RUNS_DIR, "no_change_fits.pkl")


def float_params(model):
	return {key: float(np.asarray(value).reshape(-1)[0]) for key, value in model.export_final_parameters().items()}


def no_change_fits():
	# the null models: the fit of each configuration with threshold Inf, i.e. without a change;
	# run in the calling process, cached in NULL_RUNS_DIR like the null runs
	if os.path.exists(NO_CHANGE_FITS):
		with open(NO_CHANGE_FITS, "rb") as f:
			return pickle.load(f)
	fits = {}
	for configuration in CONFIGURATIONS:
		tau, model, cusum, loss, params_history, log_likelihoods = fit(Y_change, configuration, thres = np.inf)
		fits[configuration] = {
			"null_parameters": float_params(model),
			"cusum": cusum.numpy(),
			"tau": tau.numpy(),
		}
		print(configuration, "no-change fit", fits[configuration]["null_parameters"])
	os.makedirs(NULL_RUNS_DIR, exist_ok = True)
	with open(NO_CHANGE_FITS, "wb") as f:
		pickle.dump(fits, f)
	return fits


def simulate_null(seed, null_parameters):
	tf.random.set_seed(seed)
	for n_draws in range(1, MAX_REDRAWS + 1):
		X_matrix, Y_matrix = simulate(Model = SEIR, parameters_guidance = null_parameters,
						change_param_values = { },
						cpts = [], T = T, N = N, is_prevalence = False)
		# X_matrix[t, 0, i, j] counts the moves from compartment i to j, so the column sums are
		# the compartments (S, E, I, R) at time t
		E_plus_I = tf.reduce_sum(X_matrix[:, 0, :, 1:3], axis = [1, 2]).numpy()
		if E_plus_I[SURVIVAL_DAY] > 0:
			return Y_matrix, n_draws, E_plus_I
	raise RuntimeError(f"All {MAX_REDRAWS} null epidemics with seed {seed} died out before day {SURVIVAL_DAY}.")


def null_run(job):
	rep, configuration, null_parameters = job
	path = os.path.join(NULL_RUNS_DIR, f"{configuration}_{rep:03d}.pkl")
	if os.path.exists(path):
		with open(path, "rb") as f:
			return pickle.load(f)

	run = {"rep": rep, "seed": rep, "configuration": configuration}
	try:
		Y_matrix, n_draws, E_plus_I = simulate_null(rep, null_parameters)
		tau, model, cusum, loss, params_history, log_likelihoods = fit(Y_matrix, configuration, thres = np.inf)
		cusum = cusum.numpy()
		run.update({
			"n_draws": n_draws,
			"dead_at_T": bool(E_plus_I[-1] == 0),
			"death_day": int(np.argmax(E_plus_I == 0)) if E_plus_I[-1] == 0 else None,
			"reported_onsets": float(tf.reduce_sum(Y_matrix[:, 0, 1, 2])),
			"reported_deaths": float(tf.reduce_sum(Y_matrix[:, 0, 2, 3])),
			"max_cusum": float(np.max(cusum)),
			"min_cusum": float(np.min(cusum)),
			"tau_argmax": int(np.argmax(cusum)) + 1,   # cusum[i] belongs to the candidate tau = i + 1
			"est_params": {key: np.asarray(value) for key, value in model.export_final_parameters().items()},
			"error": None,
		})
	except Exception as e:
		run.update({"max_cusum": np.nan, "error": repr(e)})
		return run

	with open(path, "wb") as f:
		pickle.dump(run, f)
	return run


def tune_thresholds(n_processes):
	from tqdm import tqdm

	null_models = no_change_fits()

	jobs = [(rep, configuration, null_models[configuration]["null_parameters"])
			for rep in range(N_REPS) for configuration in CONFIGURATIONS]

	os.makedirs(NULL_RUNS_DIR, exist_ok = True)

	# one TensorFlow thread per process; the spawned processes read these when TensorFlow starts
	os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
	os.environ["TF_NUM_INTEROP_THREADS"] = "1"

	with multiprocessing.get_context("spawn").Pool(n_processes, maxtasksperchild = 1) as pool:
		null_runs = list(tqdm(pool.imap_unordered(null_run, jobs), total = len(jobs)))
	null_runs.sort(key = lambda run: (run["configuration"], run["rep"]))

	failed = [run for run in null_runs if run["error"] is not None]
	if failed:
		raise RuntimeError(f"{len(failed)} null runs failed, e.g. {failed[0]}")

	thresholds = {configuration: float(np.quantile([run["max_cusum"] for run in null_runs if run["configuration"] == configuration], q = LEVEL))
				  for configuration in CONFIGURATIONS}

	# plain dicts and numpy arrays only, so that the pickle loads across pandas versions
	with open("Real_Data/Ebola/mc_thres.pkl", "wb") as f:
		pickle.dump({
			"thresholds": thresholds,
			"level": LEVEL,
			"n_reps": N_REPS,
			"null_parameters": {configuration: null_models[configuration]["null_parameters"] for configuration in CONFIGURATIONS},
			"no_change_fits": null_models,
			"T": T,
			"survival_day": SURVIVAL_DAY,
			"null_runs": null_runs
		}, f)

	for configuration in CONFIGURATIONS:
		runs = [run for run in null_runs if run["configuration"] == configuration]
		statistics = np.array([run["max_cusum"] for run in runs])
		print(f"{configuration}: threshold {thresholds[configuration]:.2f};",
			  "max cusum 50/90/95/99 %: " + " / ".join(f"{q:.2f}" for q in np.quantile(statistics, [0.5, 0.9, LEVEL, 0.99])) + ";",
			  f"draws per seed {np.mean([run['n_draws'] for run in runs]):.2f};",
			  f"dead at T {np.mean([run['dead_at_T'] for run in runs]):.2f};",
			  f"not converged (min cusum < -1) {sum(run['min_cusum'] < -1 for run in runs)}")


if __name__ == "__main__":

	parser = argparse.ArgumentParser(description="Fit the Ebola data, optionally tuning the thresholds first.")
	parser.add_argument("--threshold_tuning", action = "store_true",
					 help = f"recompute mc_thres.pkl: {len(CONFIGURATIONS)} no-change fits, then {len(CONFIGURATIONS)} x N_REPS null fits of {N_GRAD_STEPS:,} steps, run in parallel")
	parser.add_argument("--n_processes", type = int, default = os.cpu_count())
	args = parser.parse_args()

	if args.threshold_tuning:
		tune_thresholds(args.n_processes)

	with open("Real_Data/Ebola/mc_thres.pkl", "rb") as f:
		thresholds = pickle.load(f)["thresholds"]
	print(thresholds)


	results = {}
	for configuration in CONFIGURATIONS:
		results[configuration] = fit_data(configuration, thresholds)
		print(configuration, results[configuration]["model"].export_final_parameters())

	with open("Real_Data/Ebola/ebola_results.pkl", "wb") as f:
		pickle.dump(results, f)
