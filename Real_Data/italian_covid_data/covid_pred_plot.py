# Predictive check of one fit of the detection model (fig:covid_pred in the paper for threshold
# 100): the observed active cases against the pointwise 95% band (2.5% and 97.5% quantiles) of
# N_SIM epidemics simulated forward from the fitted segmented model, with the estimated changes,
# over the same time horizon. The simulations are seeded (seed 0). Reads
# results/thres_<threshold>.pkl, caches the simulated observations
# (day, epidemic, 1, compartment S, E, I, R, A, H) in results/sim_thres<threshold>.pkl, which is
# reused if present, and writes covid_pred.png, its name. Needs plotly and kaleido (see covid_curve_plot.py).

import argparse
import os
import pickle
import sys

import numpy as np
import pandas as pd
import tensorflow as tf

HERE     = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = HERE
import epic.model
sys.modules.setdefault("model", epic.model)  # the pickles in results/ store SEIRAH objects of the former top-level module "model"

from epic import SEIRAH, simulate

N_SIM = 50
SEED  = 0
PAPER_THRESHOLD = 100  # the threshold of the paper's figures


def simulate_fit(result, T):
	# the parameters that change at the estimated changes, one value per segment; every other
	# parameter, estimated or known, at its fitted value
	model = result["model"]
	final_params = result["final_params"]
	changing_keys = model.change_par_keys
	parameters_sim = {key: (True if key in changing_keys else float(np.ravel(value)[0])) for key, value in final_params.items()}
	changing_params_sim = {key: np.atleast_1d(final_params[key]) for key in changing_keys}

	tf.random.set_seed(SEED)
	Y = []
	for i in range(N_SIM):
		X_change, Y_change = simulate(
			Model = SEIRAH,
			parameters_guidance = parameters_sim,
			change_param_values = changing_params_sim,
			is_prevalence = True,
			cpts = np.asarray(result["changes"]),
			T = T,
			N = model.N)
		Y.append(np.asarray(Y_change))
	return np.stack(Y, axis = 1)


if __name__ == "__main__":

	parser = argparse.ArgumentParser(description = "Draw the predictive check of one detection fit.")
	parser.add_argument("--threshold", type = float, required = True)
	args = parser.parse_args()

	# Lombardia, 24 February to 31 July 2020
	region_df = pd.read_csv(os.path.join(DATA_DIR, 'dpc-covid19-ita-lombardia-2020.csv'), parse_dates=['data'], low_memory=False)
	lomb = region_df[region_df['denominazione_regione'] == 'Lombardia'].sort_values('data')
	day_lomb = lomb[lomb['data'].dt.date <= pd.Timestamp('2020-07-31').date()]
	T = len(day_lomb)

	with open(os.path.join(HERE, "results", f"thres_{args.threshold:g}.pkl"), "rb") as handle:
		result = pickle.load(handle)

	sim_path = os.path.join(HERE, "results", f"sim_thres{args.threshold:g}.pkl")
	if os.path.exists(sim_path):
		with open(sim_path, "rb") as handle:
			Y = pickle.load(handle)
	else:
		Y = simulate_fit(result, T)
		with open(sim_path, "wb") as handle:
			pickle.dump(Y, handle, protocol = pickle.HIGHEST_PROTOCOL)
	print(Y.shape)

	import plotly.graph_objects as go

	# observed active cases (black dots) against the pointwise 95% band of the simulated epidemics
	# (gray)
	dates = day_lomb['data']
	band = np.quantile(Y, (0.025, 0.975), axis = 1)[:, :T, 0, 2]

	fig_pred = go.Figure([
		go.Scatter(x = dates, y = band[1], mode = "lines", line = dict(width = 0), showlegend = False),
		go.Scatter(x = dates, y = band[0], mode = "lines", line = dict(width = 0), showlegend = False,
				   fill = "tonexty", fillcolor = "rgba(128, 128, 128, 0.5)"),
		go.Scatter(x = dates, y = day_lomb['totale_positivi'].values, mode = "markers", showlegend = False,
				   marker = dict(color = "black", size = 5)),
	])
	fig_pred.update_layout(
		template = "plotly_white",
		xaxis = dict(title = "Date", range = [dates.iloc[0], dates.iloc[-1]], dtick = "M1", tickformat = "%b %Y"),
		yaxis = dict(title = "Active cases"),
		width = 600, height = 440,
		margin = dict(l = 70, r = 20, t = 20, b = 60)
	)
	name = "covid_pred.png" if args.threshold == PAPER_THRESHOLD else f"covid_pred_thres{args.threshold:g}.png"
	fig_pred.write_image(os.path.join(HERE, name), width = 600, height = 440, scale = 3)
