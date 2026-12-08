# COVID-19 Lombardia (Section 6.2 of the paper): the detection reading of SEIRAH for one threshold, for
# the elbow plot of the number of detected changes against the threshold. A holds the infectious
# individuals not (yet) detected, the only ones who transmit; I the detected and isolated, observed
# as totale_positivi; H those never detected, after their infectious period; R the cleared after
# detection, observed as dimessi_guariti + deceduti. Known: p_A = 1 (everybody passes through A),
# beta_I = 0 (the isolated do not transmit) and the three clocks rho, delta, gamma_H; changing:
# beta_A, q_I, q_R; constant, estimated: gamma_R and the initial probabilities p_0E, p_0A, p_0I
# (pre-tuned). epic with 30-day windows, 4,000 Adam steps at 0.05 and the pre-tuning of the initial
# probabilities on {1e-5, 1e-4, 1e-3}.
#
# The clocks. The model steps one day at a time with probability 1 - exp(-rate), so a mean stay of
# m days needs the rate -log(1 - 1/m), not 1/m (1/3 and 1/3.5 would give a generation interval of
# 7.6 days instead of 6.5):
#   rho             = -log(1 - 1/3)         latent period 3.0 d: Russo et al. (2020) for Lombardia,
#                                           incubation 5.1-5.5 d minus 2.3 d of presymptomatic
#                                           infectiousness (He et al. 2020); Gatto et al. 3.3 d
#   delta + gamma_H = -log(1 - 1/3.6)       time in A 3.6 d, so that the mean generation interval
#                                           1 / (1 - exp(-rho)) + 1 / (1 - exp(-(delta + gamma_H)))
#                                           = 3.0 + 3.6 = 6.6 d is the serial interval in Lombardia
#                                           (Cereda et al. 2021)
#   delta           = -log(1 - 0.13 / 3.6)  detected fraction (1 - exp(-delta)) / (1 - exp(-(delta +
#                                           gamma_H))) = 0.13, the ISTAT serology for Lombardia by
#                                           July (12.7 %); a detected case is confirmed 6.6 d after
#                                           infection (Zardini et al. 2021: about 7 d after mid-March)
# Known values 1 and 0 are stored as logit(1) = +inf and log(0) = -inf, which sigmoid and exp map
# back exactly.
#
# Fits every threshold of the elbow plot (THRESHOLDS, or those given), one single-threaded process
# per threshold and at most --n_processes at a time, the small thresholds first since they detect
# more changes and run longest (14-30 min each). Each fit is written to results/thres_<threshold>.pkl
# next to this file; the folder gets DONE when every threshold has its pickle, FAILED otherwise.
# Thresholds given on the command line split the run over several machines

import argparse
import functools
import multiprocessing
import os
import pickle
import time

import numpy as np
import pandas as pd
import tensorflow as tf

HERE     = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = HERE
from epic import detection, epic, SEIRAH, PAL

RESULTS_DIR = os.path.join(HERE, "results")

THRESHOLDS = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 150, 200, 250, 300, 350, 400, 450, 500, 600, 700, 800, 900, 1000]


#### DATA
# Lombardia, 24 February to 31 July 2020
region_df = pd.read_csv(os.path.join(DATA_DIR, 'dpc-covid19-ita-lombardia-2020.csv'), parse_dates=['data'], low_memory=False)

region_name = 'Lombardia'
lomb = region_df[region_df['denominazione_regione'] == region_name].sort_values('data')
day_lomb = lomb[lomb['data'].dt.date <= pd.Timestamp('2020-07-31').date()]
T = len(day_lomb)

pop_df = pd.read_csv(os.path.join(DATA_DIR, 'popolazione-istat-regione-range.csv'))
N = int(pop_df.loc[pop_df['denominazione_regione'] == region_name, 'totale_generale'].sum())  # population size

# prevalence data of the compartments (S, E, I, R, A, H): I = currently positive, R = recovered + deceased
data_array_SEIRAH = np.zeros((T, 1, 6), dtype=np.float32)
data_array_SEIRAH[:, 0, 2] = day_lomb['totale_positivi'].values
data_array_SEIRAH[:, 0, 3] = (day_lomb['deceduti'] + day_lomb['dimessi_guariti']).values


#### SETTINGS: the detection model, the optimiser and the pre-tuning
LATENT_DAYS   = 3.0
A_DAYS        = 3.6
DETECTED_FRAC = 0.13

RHO      = float(-np.log(1 - 1/LATENT_DAYS))
EXIT_A   = float(-np.log(1 - 1/A_DAYS))               # delta + gamma_H
DELTA    = float(-np.log(1 - DETECTED_FRAC/A_DAYS))
GAMMA_H  = EXIT_A - DELTA

parameters_guidance = {
	"p_0E"    : False,
	"p_0I"    : False,
	"p_0R"    : 0.0,
	"p_0A"    : False,
	"p_0H"    : 0.0,
	"q_S"     : 0.0,
	"q_E"     : 0.0,
	"q_I"     : True,
	"q_R"     : True,
	"q_A"     : 0.0,
	"q_H"     : 0.0,
	"p_A"     : 1.0,
	"rho"     : RHO,
	"delta"   : DELTA,
	"gamma_R" : False,
	"gamma_H" : GAMMA_H,
	"beta_A"  : True,
	"beta_I"  : 0.0
}

pre_tuning_grid = {
	"p_0E" : [1e-05, 1e-04, 1e-03,],
	"p_0A" : [1e-05, 1e-04, 1e-03,],
	"p_0I" : [1e-05, 1e-04, 1e-03,],
}

WIN_SIZE      = 30
LEARNING_RATE = 0.05
N_GRAD_STEPS  = 4000

likelihood = lambda: PAL(is_prevalence=True, n_grad_steps = N_GRAD_STEPS, optimizer = lambda: tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE))


def fit(threshold, verbose = False):
	# records every window of epic without changing it: epic calls GLR through its module detection
	windows = []
	GLR = detection.GLR

	def GLR_recorded(tau_candidate, y_rw, likelihood, model):
		cusum, loss, params_history, log_likelihoods = GLR(tau_candidate, y_rw, likelihood, model)
		index_hat = int(tf.math.argmax(cusum))
		windows.append({
			"left_window"  : int(tau_candidate[0, -1]) - 1,
			"right_window" : int(tau_candidate[-1, -1]),
			"statistic"    : float(cusum[index_hat]),
			"tau_star"     : tau_candidate[index_hat, :].numpy(),
			"detected"     : bool(cusum[index_hat] > threshold),
		})
		return cusum, loss, params_history, log_likelihoods

	detection.GLR = GLR_recorded

	start = time.time()
	changes, model, log_likelihoods = epic(data_array_SEIRAH,
		N = N,
		Model = SEIRAH,
		win_size = WIN_SIZE,
		is_prevalence = True,
		parameter_guidance = parameters_guidance,
		thres = threshold,
		pre_tuning_grid = pre_tuning_grid,
		likelihood = likelihood,
		verbose = verbose)
	runtime = time.time() - start

	detection.GLR = GLR

	# the last window always ends at T with no further change, so its last log-likelihood is
	# that of the final fit on all T days (relative, comparable across thresholds on these data)
	return {
		"threshold"      : threshold,
		"changes"        : changes.numpy(),
		"n_changes"      : int(tf.size(changes)),
		"log_likelihood" : float(log_likelihoods[-1]),
		"final_params"   : model.export_final_parameters(),
		"windows"        : windows,
		"runtime"        : runtime,
		"T"              : T,
		"N"              : N,
		"model"          : model,
	}


def fit_and_save(threshold, verbose = False):
	# one threshold, written to its pickle; an error is reported, not raised, so that the other
	# thresholds of the pool still run
	try:
		result = fit(threshold, verbose)
	except Exception as e:
		return threshold, repr(e)

	with open(os.path.join(RESULTS_DIR, f"thres_{threshold:g}.pkl"), "wb") as handle:
		pickle.dump(result, handle, protocol=pickle.HIGHEST_PROTOCOL)

	print(f"threshold {threshold:g}: changes {result['changes']}, log-likelihood {result['log_likelihood']:.1f},",
		  f"runtime {result['runtime'] / 60:.1f} min", flush = True)
	return threshold, None


if __name__ == "__main__":

	parser = argparse.ArgumentParser(description = "Fit the COVID data of Lombardia with the detection model for the thresholds of the elbow plot.")
	parser.add_argument("--thresholds", type = float, nargs = "+", default = THRESHOLDS)
	parser.add_argument("--n_processes", type = int, default = os.cpu_count())
	args = parser.parse_args()

	thresholds = sorted(args.thresholds)

	os.makedirs(RESULTS_DIR, exist_ok = True)
	for marker in ("DONE", "FAILED"):
		if os.path.exists(os.path.join(HERE, marker)):
			os.remove(os.path.join(HERE, marker))

	# one TensorFlow thread per process, as in the committed runs; the spawned processes read these
	# when TensorFlow starts
	os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
	os.environ["TF_NUM_INTEROP_THREADS"] = "1"
	os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

	# the pool starts the jobs in the order given, the small thresholds first; one process prints
	# the progress of epic
	run = functools.partial(fit_and_save, verbose = args.n_processes == 1)
	with multiprocessing.get_context("spawn").Pool(args.n_processes, maxtasksperchild = 1) as pool:
		outcomes = list(pool.imap_unordered(run, thresholds))

	failed = [f"threshold {threshold:g}: {error}" for threshold, error in outcomes if error is not None]
	if failed:
		with open(os.path.join(HERE, "FAILED"), "w") as handle:
			handle.write("\n".join(failed) + "\n")
		print("\n".join(failed))
	else:
		open(os.path.join(HERE, "DONE"), "w").close()
