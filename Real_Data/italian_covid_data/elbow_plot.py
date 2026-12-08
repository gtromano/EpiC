# The elbow plot of the detection model (covid_detection_fit.py) for the paper: covid_elbow.pdf, the
# negative log-likelihood of the final fit against the number of changes, y-axis from 0, one point
# per distinct set of changes, labelled with the thresholds that find it; the fit of the plateau
# 80-600 (9 March and 5 May), which contains the threshold 100 of the figures, is red.
# Also writes results/elbow_summary.csv

import glob
import os
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
import epic.model
sys.modules.setdefault("model", epic.model)  # the pickles in results/ store SEIRAH objects of the former top-level module "model"


FIRST_DAY = pd.Timestamp("2020-02-24")  # data.iloc[0]

DETECTION = "#2a78d6"
CHOSEN    = "#d62728"  # red
CHOSEN_THRESHOLD = 100
MUTED     = "#8a8985"
TEXT      = "#52514e"
GRID      = "#e6e5e1"

results = []
for path in glob.glob(os.path.join(HERE, "results", "thres_*.pkl")):
	with open(path, "rb") as handle:
		results.append(pickle.load(handle))
results.sort(key = lambda r: r["threshold"])


def day(tau):
	return (FIRST_DAY + pd.Timedelta(days = int(tau) - 1)).strftime("%d %b")


summary = pd.DataFrame({
	"threshold"      : [r["threshold"] for r in results],
	"n_changes"      : [r["n_changes"] for r in results],
	"changes"        : [" ".join(str(c) for c in r["changes"]) for r in results],
	"dates"          : [", ".join(day(c) for c in r["changes"]) for r in results],
	"log_likelihood" : [r["log_likelihood"] for r in results],
	"n_windows"      : [len(r["windows"]) for r in results],
	"runtime_min"    : [r["runtime"] / 60 for r in results],
})
summary.to_csv(os.path.join(HERE, "results", "elbow_summary.csv"), index = False)
print(summary.to_string(index = False))

rows = []
for r in results:
	p = r["final_params"]
	starts = [1] + [int(c) + 1 for c in r["changes"]]
	for k, start in enumerate(starts):
		rows.append({
			"threshold" : r["threshold"],
			"segment"   : k + 1,
			"from"      : (FIRST_DAY + pd.Timedelta(days = start - 1)).strftime("%d %b"),
			"beta_A"    : np.atleast_1d(p["beta_A"])[k],
			"q_I"       : np.atleast_1d(p["q_I"])[k],
			"q_R"       : np.atleast_1d(p["q_R"])[k],
			"gamma_R"   : float(p["gamma_R"]),
			"p_0E"      : float(p["p_0E"]),
			"p_0A"      : float(p["p_0A"]),
			"p_0I"      : float(p["p_0I"]),
		})
estimates = pd.DataFrame(rows)
estimates.to_csv(os.path.join(HERE, "results", "estimates.csv"), index = False, float_format = "%.4g")

def style(ax):
	ax.grid(True, color = GRID, linewidth = 0.8)
	ax.set_axisbelow(True)
	for side in ("top", "right"):
		ax.spines[side].set_visible(False)


plt.rcParams.update({"axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT,
					 "font.size": 8})


# the negative log-likelihood of the final fit against the number of changes, one point per
# distinct set of changes; the line joins the best fit for each number of changes. The fit of the
# chosen threshold is red.
fits = summary.groupby("changes", sort = False).agg(
	n_changes = ("n_changes", "first"), log_likelihood = ("log_likelihood", "first"),
	thresholds = ("threshold", lambda t: list(t))).reset_index()
fits["nll"] = -fits["log_likelihood"]
best = fits.loc[fits.groupby("n_changes")["nll"].idxmin()].sort_values("n_changes")
other = fits.drop(best.index)
chosen = fits[fits["thresholds"].map(lambda t: CHOSEN_THRESHOLD in t)]

fig, ax = plt.subplots(figsize = (4.6, 3))
ax.plot(best["n_changes"], best["nll"], color = DETECTION, linewidth = 1.5, zorder = 2)
ax.scatter(best["n_changes"], best["nll"], s = 24, color = DETECTION, edgecolor = "white", linewidth = 0.8, zorder = 3)
ax.scatter(other["n_changes"], other["nll"], s = 24, facecolor = "white", edgecolor = DETECTION, linewidth = 1.2, zorder = 2.5)
ax.scatter(chosen["n_changes"], chosen["nll"], s = 40, color = CHOSEN, edgecolor = "white", linewidth = 0.8, zorder = 4)
for _, row in fits.iterrows():
	t = row["thresholds"]
	label = f"{t[0]:g}" if len(t) == 1 else f"{t[0]:g}–{t[-1]:g}"
	ax.annotate(label, (row["n_changes"], row["nll"]), textcoords = "offset points", xytext = (5, 3),
				ha = "left", va = "center", color = CHOSEN if CHOSEN_THRESHOLD in t else TEXT, fontsize = 7)
ax.set_ylim(0, 1.04 * fits["nll"].max())
ax.set_xlim(-0.5, fits["n_changes"].max() + 1.5)
ax.set_xticks(range(0, fits["n_changes"].max() + 1))
ax.set_xlabel("Number of detected changes")
ax.set_ylabel("Negative log-likelihood")
style(ax)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "covid_elbow.pdf"))
