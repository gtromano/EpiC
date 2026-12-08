# EpiC

Code for the paper *Fast Detection of Abrupt Changes in Epidemiological Models*.

EpiC detects abrupt changes in the parameters of stochastic compartmental epidemic models (SIR,
SEIR, SEIRAH), such as a change in the transmission rate after an intervention, from noisy
prevalence or incidence counts. It runs a likelihood-ratio test for a change over a growing window
and fits every candidate changepoint at once with the Poisson approximate likelihood, in
TensorFlow, so a laptop CPU is enough.

## Repository structure

| Folder | Contents |
| --- | --- |
| [`package/`](package) | The Python package `epic`, installable with pip ([its README](package/README.md)) |
| [`Simulations/`](Simulations) | The simulation study: scripts, calibrated thresholds, outputs and figures |
| [`Simulations/interactives/`](Simulations/interactives) | Self-contained interactive `html` figures of the simulation study |
| [`Real_Data/`](Real_Data) | The applications to the 1995 Ebola outbreak and to COVID-19 in Lombardia |
| [`Empirical_Bounds_Evaluation/`](Empirical_Bounds_Evaluation) | The detectability constant of the theory for the SIR model, against the changepoint location |

## Example

Install the package with `pip install "git+https://github.com/gtromano/EpiC#subdirectory=package"`,
then simulate an SIR epidemic whose transmission rate `beta` changes on day 80 and detect the change:

```python
from epic import SIR, PAL, simulate, epic
guidance = {"p_0I": 0.01, "p_0R": 0.0, "q_S": 0.0, "q_I": 0.11, "q_R": 0.0, "gamma": 0.2 / 1.5, "beta": True}
x, y = simulate(SIR, guidance, {"beta": [0.2, 0.25]}, cpts=[80], T=200, N=100_000)
tau, model, _ = epic(y, 100_000, SIR, guidance, thres=6.29, likelihood=lambda: PAL(n_grad_steps=1000), win_size=40)
```

`tau` holds the estimated changepoints and `model.export_final_parameters()` the estimates in
each segment. The scripts in `Simulations/` and `Real_Data/` reproduce the paper; run them from
the repository root after `pip install -e package`.

## Authors

Florian Pein, Lorenzo Rimella and Gaetano Romano.

## License

GPL-3.0-or-later: you can redistribute and modify this code under the terms of the GNU General
Public License, version 3 or (at your option) any later version. See [`LICENSE`](LICENSE).
