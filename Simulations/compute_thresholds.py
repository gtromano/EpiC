#!/usr/bin/env python
"""
Thresholds c_T^N of the simulation study, computed from the null study (1_control_script.py).

For each configuration, the threshold is the 95%-quantile of the test statistic (the maximum of
the cusum) over all null runs, pooled over the parameter scenarios of the null study. The quantile
is numpy's default (linear interpolation), which is R's default, type 7.

An earlier version used only the 100 runs per configuration with q_I = 0.11, p_0I = 0.01 and
N = 1e6. In the three earlier null runs that gave the same thresholds within its sampling error
(about +-0.6 to 1.5), while all 450 runs give a 2-3 times smaller error.

Run from the repository root, after 1_control_run_simulation.sh:
    python Simulations/compute_thresholds.py

The csv has one row per configuration, so the scripts read the thresholds by name with
load_thresholds() and do not depend on the order of the rows.
"""
import argparse

import numpy as np
import pandas as pd

CONFIGURATIONS = ["bT", "bT_gF", "bT_gF_qIF", "bT_gF_pIF_qIF"]
LEVEL = 0.95


def compute_thresholds(null_outputs):
    df = pd.read_pickle(null_outputs)

    missing = df["cusum"].isna().sum()
    if missing > 0:
        raise ValueError(f"{missing} null runs in {null_outputs} have no cusum (failed runs). Check them before computing thresholds.")

    max_cusum = df["cusum"].apply(lambda cusum: float(np.max(cusum)))
    thresholds = max_cusum.groupby(df["configuration"]).quantile(LEVEL)
    counts = max_cusum.groupby(df["configuration"]).size()

    if sorted(thresholds.index) != sorted(CONFIGURATIONS):
        raise ValueError(f"Expected the configurations {CONFIGURATIONS}, found {list(thresholds.index)}.")

    return pd.DataFrame({
        "configuration": CONFIGURATIONS,
        "threshold": [thresholds[c] for c in CONFIGURATIONS],
        "n_null_runs": [counts[c] for c in CONFIGURATIONS],
    })


def load_thresholds(path="Simulations/thresholds.csv"):
    """Thresholds as a dict {configuration: threshold}."""
    table = pd.read_csv(path)
    thresholds = dict(zip(table["configuration"], table["threshold"].astype(float)))
    missing = [c for c in CONFIGURATIONS if c not in thresholds]
    if missing:
        raise ValueError(f"{path} has no threshold for {missing}.")
    return thresholds


def main():
    parser = argparse.ArgumentParser(description="Compute the thresholds from the null study.")
    parser.add_argument("--null_outputs", default="Simulations/outputs/1_control_outputs.pkl")
    parser.add_argument("--output_file", default="Simulations/thresholds.csv")
    args = parser.parse_args()

    table = compute_thresholds(args.null_outputs)
    table.to_csv(args.output_file, index=False)
    print(f"Thresholds from {args.null_outputs} (all null runs, {LEVEL:.0%}-quantile):")
    print(table.to_string(index=False))
    print(f"Written to {args.output_file}")


if __name__ == "__main__":
    main()
