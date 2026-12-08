#!/usr/bin/env python
import pandas as pd
import os
import argparse

def merge_simulations(input_dir, output_file):
    # List all pickle files in the input directory
    files = [f for f in os.listdir(input_dir) if f.endswith(".pkl")]
    if not files:
        print("No pickle files found in", input_dir)
        return
    df_list = []
    for file in files:
        file_path = os.path.join(input_dir, file)
        try:
            df = pd.read_pickle(file_path)
            df_list.append(df)
        except Exception as e:
            print(f"Error reading {file_path}: {e}")
    # Merge all simulation results
    combined = pd.concat(df_list, ignore_index=True)
    combined.to_pickle(output_file)
    print(f"Merged results saved to {output_file}")

def main():
    parser = argparse.ArgumentParser(description="Merge individual simulation pickle files.")
    parser.add_argument("--input_dir", type=str, default="temp_simulations", help="Directory containing simulation pickle files")
    parser.add_argument("--output_file", type=str, default="Simulations/combined_results.pkl", help="File to save merged results")
    args = parser.parse_args()
    
    # Ensure output directory exists
    out_dir = os.path.dirname(args.output_file)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    
    merge_simulations(args.input_dir, args.output_file)

if __name__ == "__main__":
    main()
