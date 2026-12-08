# EpiC

EpiC detects abrupt changes in the parameters of stochastic compartmental epidemic models (SIR,
SEIR, SEIRAH), such as a drop in the transmission rate after an intervention, from noisy
prevalence or incidence counts. It is the Python implementation of

> F. Pein, L. Rimella and G. Romano. *Fast Detection of Abrupt Changes in Epidemiological Models.*

The likelihood is the Poisson approximate likelihood (PAL) filter. Every candidate changepoint of a
window is fitted at once, as one batch, with TensorFlow, so a CPU is enough.

## Installation

```bash
pip install epic-changepoint
```

or the development version from GitHub:

```bash
pip install "git+https://github.com/gtromano/EpiC#subdirectory=package"
```

It needs Python 3.10 or later, TensorFlow 2.21 or later and TensorFlow Probability 0.25 or later.
`pip install "epic-changepoint[plot]"` also installs pandas and plotnine for `plot_epidemic`.

## Example

Simulate an SIR epidemic of 200 days whose transmission rate `beta` rises from 0.2 to 0.25 on day
80, observed through binomial reporting of the infected, and estimate the change:

```python
import tensorflow as tf
from epic import SIR, PAL, simulate, epic

N = 100_000
known = {"p_0I": 0.01, "p_0R": 0.0, "q_S": 0.0, "q_I": 0.11, "q_R": 0.0, "gamma": 0.2 / 1.5}
guidance = {**known, "beta": True}   # beta changes; the other parameters are known

tf.random.set_seed(1)
x, y = simulate(SIR, guidance, change_param_values={"beta": [0.2, 0.25]}, cpts=[80], T=200, N=N)

tau, model, _ = epic(
    y, N=N, Model=SIR, parameter_guidance=guidance, thres=6.29, win_size=40,
    likelihood=lambda: PAL(n_grad_steps=1000,
                           optimizer=lambda: tf.keras.optimizers.Adam(learning_rate=0.01)),
)
print(tau.numpy())                              # estimated changepoints
print(model.export_final_parameters()["beta"])  # beta in each segment
```

This prints a change close to day 80 and the two estimated values of `beta`, close to 0.2 and
0.25. It takes about two minutes on a laptop CPU. The threshold 6.29 is the one the paper calibrates on simulated epidemics
without a change for this setting (`bT` in
[`Simulations/thresholds.csv`](https://github.com/gtromano/EpiC/blob/main/Simulations/thresholds.csv)).
Calibrate it again for other models, series lengths or population sizes.

## What the package provides

| Name | What it is |
| --- | --- |
| `epic` | The EpiC algorithm: several changepoints, found with a growing window |
| `epic_single_change` | The test for a single changepoint over the whole series |
| `SIR`, `SEIR`, `SEIRAH` | The compartmental models. `SEIRAH` takes prevalence data only |
| `AsymptoticSIR` | The deterministic limit of `SIR` (cannot be simulated) |
| `PAL` | The Poisson approximate likelihood and its Adam optimiser |
| `simulate` | Draws an epidemic and its observations from a model with given changepoints |
| `pre_tuning` | The grid search for starting values that `epic` runs first |
| `plot_epidemic` | A quick plot of a series with its changepoints (needs the `plot` extra) |

Every model takes a **parameter guidance** dictionary with one entry per parameter: `True` if it
changes at the changepoints, `False` if it is unknown but constant, or its value if it is known.
A changepoint `tau` means that `y[0:tau]` come before the change and `y[tau:]` after it. The
docstrings of `epic` and `epic_single_change` give every argument.

## Reproducing the paper

The simulation study is in
[`Simulations/`](https://github.com/gtromano/EpiC/tree/main/Simulations), the applications to
the Ebola and COVID-19 data are in
[`Real_Data/`](https://github.com/gtromano/EpiC/tree/main/Real_Data), and the interactive
figures are in
[`Simulations/interactives/`](https://github.com/gtromano/EpiC/tree/main/Simulations/interactives).

## License

GPL-3.0-or-later: you can redistribute and modify it under the terms of the GNU General
Public License, version 3 or (at your option) any later version. See `LICENSE.txt`.
