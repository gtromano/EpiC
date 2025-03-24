#!/usr/bin/env python
import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import traceback
import sys
import os
import re
import argparse

# Import your simulation table generator and modules
from generate_sim_table import generate_table
sys.path.append('package/EpiC/')
from model import SIR
from likelihoods import PAL
from simulate import simulate
from utils import plot_epidemic
from epic import epic, epic_single_change, pre_tuning

def safe_run_one_scenario(params):
    """
    Wrapper that runs a simulation and catches errors.
    """
    try:
        return run_one_scenario(params)
    except Exception as e:
        print(f"Error in simulation: {str(e)}")
        traceback.print_exc()
        return pd.DataFrame()  # Return empty DataFrame on error

def run_one_scenario(params):
    """
    Runs the SIR simulation scenario using the parameters from the row.
    (Code is largely unchanged from your original run_one_scenario.)
    """
    # Unpack parameters
    reps = params['reps']
    beta = params['beta'] 
    gamma = params['gamma']
    delta_g1 = 0 
    delta_g2 = 0 
    delta_b1 = 0 
    delta_b2 = 0
    cpts = [25, 75]
    p_0I = params['p_0I'] 
    p_0R = params['p_0R'] 
    q_S = params['q_S']
    q_I = params['q_I'] 
    q_R = params['q_R'] 
    N = params['N']

    # # Load thresholds from file
    # thresholds_temp = pd.read_csv("Simulations/thresholds.csv")
    # thresholds = {
    #     "bT": thresholds_temp.x[0],
    #     "bT_gF": thresholds_temp.x[1],
    #     "bT_gF_qIF": thresholds_temp.x[2],
    #     "bT_gF_pIF_qIF": thresholds_temp.x[3]
    # }

    thresholds = {
        "bT": np.inf,
        "bT_gF": np.inf,
        "bT_gF_qIF": np.inf,
        "bT_gF_pIF_qIF": np.inf
    }

    ### Generate data using your simulate function
    parameters_sim = {
        "p_0I": p_0I,
        "p_0R": p_0R,
        "q_S": q_S,
        "q_I": q_I,
        "q_R": q_R,
        "gamma": True,
        "beta": True
    }
    my_data_x, my_data_y = simulate(
        Model=SIR,
        parameters_guidance=parameters_sim,
        change_param_values={
            "gamma":  [gamma, gamma + delta_g1, gamma + delta_g1 + delta_g2],
            "beta": [beta, beta + delta_b1, beta + delta_b1 + delta_b2]
        },
        cpts=cpts,
        T=200,
        N=np.float32(N)
    )

    # Define inner function to run a single change scenario
    def run_single_change(parameter_guidance, thres, learning_rate, n_grad_steps, param_grid=None):
        try:

            if param_grid is not None:
                alternative_inits = pre_tuning(my_data_y, N = N, Model = SIR,
                                            parameter_guidance = parameter_guidance,
                                            param_grid = param_grid,
                                            likelihood = lambda: PAL(optimizer = lambda: tf.keras.optimizers.Adam(learning_rate=learning_rate), n_grad_steps=200))
                my_SIR = lambda *args, **kwargs: SIR(*args, **kwargs, optimisation_parameters_inits = alternative_inits)
            else:
                my_SIR = SIR

            out = epic_single_change(
                y=my_data_y,
                N=N,
                Model = my_SIR, 
                parameter_guidance=parameter_guidance,
                thres=thres,
                likelihood=lambda: PAL(optimizer=lambda:  tf.keras.optimizers.Adam(learning_rate=learning_rate), n_grad_steps=n_grad_steps),
                verbose=False
            )

            if len(out[0]) == 0:
                out = ([-1], out[1], out[2])
            else:
                out = (out[0].numpy(), out[1], out[2])
            return out
        except Exception as e:
            return {"result": None, "error": str(e)}

    # Run for the different configurations
    bT = [run_single_change(
        {"p_0I": p_0I, "p_0R": p_0R, "q_S": q_S, "q_I": q_I, "q_R": q_R,
         "gamma": gamma, "beta": True},
        thres=thresholds["bT"],
        learning_rate=0.01,
        n_grad_steps=2000
    )]
    
    bT_gF = [run_single_change(
        {"p_0I": p_0I, "p_0R": p_0R, "q_S": q_S, "q_I": q_I, "q_R": q_R,
         "gamma": False, "beta": True},
        thres=thresholds["bT_gF"],
        learning_rate=0.01,
        n_grad_steps=3000
    )]
    
    bT_gF_qIF = [run_single_change(
        {"p_0I": p_0I, "p_0R": p_0R, "q_S": q_S, "q_I": False, "q_R": q_R,
         "gamma": False, "beta": True},
        thres=thresholds["bT_gF_qIF"],
        learning_rate=0.015,
        n_grad_steps=8000,
        param_grid={"q_I": [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.12, 0.14, 0.16, 0.18, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]}
    )]
    
    bT_gF_pIF_qIF = [run_single_change(
        {"p_0I": False, "p_0R": p_0R, "q_S": q_S, "q_I": False, "q_R": q_R,
         "gamma": False, "beta": True},
        thres=thresholds["bT_gF_pIF_qIF"],
        learning_rate=0.05,
        n_grad_steps=10000,
        param_grid={"q_I": [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.12, 0.14, 0.16, 0.18, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]}
    )]
    
    # Build the output DataFrame
    out = pd.DataFrame({
        "reps": [reps],
        "beta": [beta],
        "gamma": [gamma],
        "p_0I": [p_0I],
        "p_0R": [p_0R],
        "q_S": [q_S],
        "q_I": [q_I],
        "q_R": [q_R],
        "N": [N],
        "cpts": [cpts],
        "delta_b1": [delta_b1],
        "delta_b2": [delta_b2],
        "delta_g1": [delta_g1],
        "delta_g2": [delta_g2],
        "y": [my_data_y],
        "bT": [bT],
        "bT_gF": [bT_gF],
        "bT_gF_qIF": [bT_gF_qIF],
        "bT_gF_pIF_qIF": [bT_gF_pIF_qIF]
    })
    
    # Reshape DataFrame similar to pivot_longer in R
    configurations = ['bT', 'bT_gF', 'bT_gF_qIF', 'bT_gF_pIF_qIF']
    out_long = []
    for _, row in out.iterrows():
        base_row = {col: row[col] for col in out.columns if col not in configurations}
        for config in configurations:
            new_row = base_row.copy()
            new_row['configuration'] = config
            new_row['output'] = row[config]
            out_long.append(new_row)
    out = pd.DataFrame(out_long)
    
    # Format and transform results
    out_formatted = out.copy()
    def get_cp_est(output):
        if output and 'error' not in output:
            return output[0][0]
        return None
    def get_est_model_p(output):
        if output and 'error' not in output:
            return output[0][1].export_final_parameters()
        return None
    def get_cusum(output):
        if output and 'error' not in output:
            return output[0][2].numpy()
        return None    
    out_formatted['y_m'] = out_formatted['y'].apply(lambda data: data[:, 0, 1].numpy())
    out_formatted['cp_est'] = out_formatted['output'].apply(get_cp_est)
    out_formatted['est_model_p'] = out_formatted['output'].apply(get_est_model_p)
    out_formatted['cusum'] = out_formatted['output'].apply(get_cusum)
    out_formatted = out_formatted.drop(columns=['y', 'output'])
    
    return out_formatted

def main():
    parser = argparse.ArgumentParser(description="Run a single simulation scenario.")
    parser.add_argument("--index", type=int, required=True, help="Index of simulation to run (0-indexed)")
    parser.add_argument("--output_dir", type=str, default="temp_simulations", help="Directory to save simulation pickle")
    args = parser.parse_args()

    # Generate simulation table with your default parameters.
    REPS = 10
    sims_table = pd.concat([
        generate_table(
            reps=REPS,
            combined_grid={
                "beta": [0.2, 0.1, 0.2, 0.3, 0.2],
                "gamma": [0.2 / 1, 0.1 / 1.5, 0.2 / 1.5, 0.3 / 1.5, 0.2 / 2],
            },
            grid={"N": [1e4, 1e5, 1e7]},
            default_values={
                "p_0I": 0.01,
                "p_0R": 0.0,
                "q_S": 0.0,
                "q_I": 0.1,
                "q_R": 0.0,
            },
        ),
        generate_table(
            reps=REPS,
            combined_grid={
                "beta": [0.2, 0.1, 0.2, 0.3, 0.2],
                "gamma": [0.2 / 1, 0.1 / 1.5, 0.2 / 1.5, 0.3 / 1.5, 0.2 / 2],
            },
            grid={"p_0I": [0.01, 0.1]},
            default_values={
                "p_0R": 0.0,
                "q_S": 0.0,
                "q_I": 0.1,
                "q_R": 0.0,
                "N": 1e6,
            },
        ),
        generate_table(
            reps=REPS,
            combined_grid={
                "beta": [0.2, 0.1, 0.2, 0.3, 0.2],
                "gamma": [0.2 / 1, 0.1 / 1.5, 0.2 / 1.5, 0.3 / 1.5, 0.2 / 2],
            },
            grid={"q_I": [0.05, 0.1, 0.2, 0.5]},
            default_values={
                "p_0I": 0.01,
                "p_0R": 0.0,
                "q_S": 0.0,
                "q_R": 0.0,
                "N": 1e6,
            },
        ),
    ])


    # Check that the requested index is valid.
    if args.index < 0 or args.index >= len(sims_table):
        print("Index out of range. Simulation table has", len(sims_table), "rows.")
        return

    scenario = sims_table.iloc[args.index]
    print(f"Running simulation for scenario index {args.index} with parameters:")
    print(scenario)

    result = safe_run_one_scenario(scenario)

    # Ensure the output directory exists
    os.makedirs(args.output_dir, exist_ok=True)

    # Build a file name from the simulation parameters
    param_items = []
    for col in scenario.index:
        # Convert parameter to a string and remove spaces
        param_items.append(f"{col}-{str(scenario[col]).replace(' ', '')}")
    file_name = "_".join(param_items)
    # Sanitize file name (remove any characters not alphanumeric, underscore, dot or dash)
    file_name = re.sub(r'[^a-zA-Z0-9_.-]', '', file_name)
    file_path = os.path.join(args.output_dir, file_name + ".pkl")

    # Save the result as a pickle file
    result.to_pickle(file_path)
    print(f"Simulation result saved to {file_path}")

if __name__ == "__main__":
    main()
