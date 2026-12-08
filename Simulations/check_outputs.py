#!/usr/bin/env python
"""
Check a merged simulation output for missing scenarios and failed runs.

merge_simulations.py merges whatever pickles it finds: a scenario that failed as a whole was
saved as an empty table (no rows), and a configuration that failed has cp_est = None. This
script reports both. Run from the repository root, e.g.
    python Simulations/check_outputs.py --output_file Simulations/outputs/1_control_outputs.pkl --scenarios 450
It exits with status 1 if anything is missing or failed.
"""
import argparse
import sys

import pandas as pd

CONFIGURATIONS = ["bT", "bT_gF", "bT_gF_qIF", "bT_gF_pIF_qIF"]


def main():
    parser = argparse.ArgumentParser(description="Check a merged simulation output.")
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--scenarios", type=int, required=True, help="number of scenarios (jobs) of the run")
    args = parser.parse_args()

    df = pd.read_pickle(args.output_file)
    expected_rows = args.scenarios * len(CONFIGURATIONS)
    failed = df["cp_est"].isna()
    if "cusum" in df.columns:
        failed |= df["cusum"].isna()

    print(f"{args.output_file}: {len(df)} rows, expected {expected_rows} ({args.scenarios} scenarios x {len(CONFIGURATIONS)} configurations)")
    print("rows per configuration:", df["configuration"].value_counts().reindex(CONFIGURATIONS).fillna(0).astype(int).to_dict())
    print("failed runs per configuration:", failed.groupby(df["configuration"]).sum().reindex(CONFIGURATIONS).fillna(0).astype(int).to_dict())

    ok = len(df) == expected_rows and not failed.any()
    print("OK" if ok else "NOT OK")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
