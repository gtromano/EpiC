import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import multiprocessing as mp
from functools import partial
import traceback
from typing import List, Dict, Any, Tuple, Optional


from generate_sim_table import generate_table

import sys
sys.path.append('package/EpiC/')
from model import SIR
from likelihoods import PAL
from simulate import simulate
from utils import plot_epidemic
from epic import epic, epic_single_change



def safe_run_one_scenario(params):
    """
    Python equivalent of the R safely() wrapped function.
    """
    try:
        return run_one_scenario(params)
    except Exception as e:
        print(f"Error in simulation: {str(e)}")
        traceback.print_exc()
        return pd.DataFrame()  # Return empty DataFrame on error

def run_one_scenario(params):
    """
    Python equivalent of the R function for running SIR model scenarios.
    """

    reps=params['reps']
    beta=params['beta'] 
    gamma=params['gamma']
    delta_g1=params['delta_g1'] 
    delta_g2=params['delta_g2'] 
    delta_b1=params['delta_b1'] 
    delta_b2=params['delta_b2']
    cpts=params['cpts']
    p_0I=params['p_0I'] 
    p_0R=params['p_0R'] 
    q_S=params['q_S']
    q_I=params['q_I'] 
    q_R=params['q_R'] 
    N=params['N']

    # Load up thresholds
    thresholds_temp = pd.read_csv("Simulations/thresholds.csv")
    thresholds = {
        "bT": thresholds_temp.x[0],
        "bT_gF": thresholds_temp.x[1],
        "bT_gF_qIF": thresholds_temp.x[2],
        "bT_gF_pIF_qIF": thresholds_temp.x[3]
    }


    ### Generate data
    # Combine fixed and changing parameters
    parameters_sim = {
        "p_0I": p_0I,
        "p_0R": p_0R,
        "q_S": q_S,
        "q_I": q_I,
        "q_R": q_R,
        "gamma": True,
        "beta": True
    }

    # Call the simulate function with the combined parameters
    my_data_x, my_data_y = simulate(
        Model=SIR,
        parameters_guidance=parameters_sim,
        change_param_values={"gamma":  [gamma, gamma + delta_g1, gamma + delta_g1 + delta_g2], "beta": [beta, beta + delta_b1, beta + delta_b1 + delta_b2]},
        cpts=cpts,
        T= 200,
        N=np.float32(N)
    )

    
    # Define a function for a single change scenario
    def run_single_change(parameter_guidance, thres, learning_rate, n_grad_steps):
        try:
            out = epic(
                y=my_data_y,  # Using index 1 as R uses 1-indexing
                N=N,
                Model=SIR,
                parameter_guidance=parameter_guidance,
                thres=thres,
                win_size=40,
                likelihood=lambda: PAL(optimizer=lambda:  tf.keras.optimizers.Adam(learning_rate=learning_rate), n_grad_steps=n_grad_steps),
                verbose=True
            )
            
            if len(out[0]) == 0:
                out = ([-1], out[1])
            else:
                out = (out[0].numpy(), out[1])
                
            return out
        except Exception as e:
            # This mimics the R safely() function behavior
            return {"result": None, "error": str(e)}
    
    # Run for various configurations
    bT = [run_single_change(
        {"p_0I": p_0I, "p_0R": p_0R,
         "q_S": q_S, "q_I": q_I, "q_R": q_R,
         "gamma": gamma, "beta": True},
        thres=thresholds["bT"],
        learning_rate=0.01,
        n_grad_steps=200#0
    )]
    
    bT_gF = [run_single_change(
        {"p_0I": p_0I, "p_0R": p_0R,
         "q_S": q_S, "q_I": q_I, "q_R": q_R,
         "gamma": False, "beta": True},
        thres=thresholds["bT_gF"],
        learning_rate=0.01,
        n_grad_steps=300#0
    )]
    
    bT_gF_qIF = [run_single_change(
        {"p_0I": p_0I, "p_0R": p_0R,
         "q_S": q_S, "q_I": False, "q_R": q_R,
         "gamma": False, "beta": True},
        thres=thresholds["bT_gF_qIF"],
        learning_rate=0.015,
        n_grad_steps=800#0
    )]
    
    bT_gF_pIF_qIF = [run_single_change(
        {"p_0I": False, "p_0R": p_0R,
         "q_S": q_S, "q_I": False, "q_R": q_R,
         "gamma": False, "beta": True},
        thres=thresholds["bT_gF_pIF_qIF"],
        learning_rate=0.05,
        n_grad_steps=1000#0
    )]
    
    # Create a DataFrame (equivalent to the R tibble)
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
    
    # Reshape the DataFrame (similar to pivot_longer in R)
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
    
    # Format and transform the results similar to the R code
    out_formatted = out.copy()
    
    
    def get_cp_est(output):
        if output and 'error' not in output:
            return output[0][0]
        return None
    
    def get_est_model_p(output):
        if output and 'error' not in output:
            return output[0][1].export_final_parameters()
        return None
    
    # Apply transformations
    out_formatted['y_m'] = out_formatted['y'].apply(lambda data: data[:, 0, 1].numpy())
    out_formatted['cp_est'] = out_formatted['output'].apply(get_cp_est)
    out_formatted['est_model_p'] = out_formatted['output'].apply(get_est_model_p)
    
    # Drop unnecessary columns (equivalent to select(-y, -output) in R)
    out_formatted = out_formatted.drop(columns=['y', 'output'])
    
    return out_formatted

def process_row(i, sims_table):
    """Process a single simulation scenario."""
    print(f"Starting simulation {i+1}/{len(sims_table)}")
    params = sims_table.iloc[i]
    return safe_run_one_scenario(params)

def run_parallel_simulations(sims_table, cores=None):
    """
    Run simulations in parallel using Python's multiprocessing.
    
    Args:
        sims_table: DataFrame containing simulation parameters
        cores: Number of CPU cores to use (defaults to all available)
    
    Returns:
        List of DataFrames with simulation results
    """
    if cores is None:
        cores = mp.cpu_count()
    
    print(f"Running simulations on {cores} cores")

    # Create a pool of workers
    with mp.Pool(processes=cores) as pool:
        results = pool.starmap(process_row, [(i, sims_table) for i in range(len(sims_table))])
    
    return results


def main():
    """Main function to run a single test scenario"""
    
    try:
        # # Load the simulation table
        # print("Loading simulation table...")
        # sims_table = pd.read_pickle("Simulations/simulation_table.pkl")
        # print(f"Loaded simulation table with {len(sims_table)} parameter combinations")
    
        REPS = 30
        heights = [0.01, 0.03, 0.05]
        sims_table = generate_table(
            reps=REPS,
            combined_grid={
                "beta": [0.2] * 9,
                "gamma": [0.2 / 1.5] * 9,
                "delta_b1": heights + heights + [-h for h in heights],
                "delta_b2": heights + [-h for h in heights] + heights
            },
            grid={"N": [1e5, 1e6]},
            change_params={"delta_g1": [0], "delta_g2": [0]},
            default_values={
                "cpts": [25, 75],
                "p_0I": 0.01,
                "p_0R": 0.0,
                "q_I": 0.1,
                "q_S": 0.0,
                "q_R": 0.0
            }
        )

        # # Test with just the first row of the simulation table
        # print("Running a single test scenario...")
        # params = sims_table.iloc[0]  # Get the first row
        
        # # Run the scenario on a single thread
        # result = run_one_scenario(params)
        
        # # Print summary of the result
        # print("Single scenario test completed")
        # print(f"Result dataframe has {len(result)} rows and {len(result.columns)} columns")
        # print("Column names:", result.columns.tolist())
        
        # # Save the test result
        # result.to_pickle("Simulations/test_scenario_result.pkl")
        # print("Test result saved to Simulations/test_scenario_result.pkl")
        
        cores = 4
            
        # Ask for number of scenarios to run
        num_scenarios = 8#len(sims_table)
        
        # Run the selected number of scenarios
        if num_scenarios > len(sims_table):
            num_scenarios = len(sims_table)
        
        # Use only the subset of the table
        subset_table = sims_table.iloc[:num_scenarios]
        
        # Run the simulations in parallel
        results = run_parallel_simulations(subset_table, cores=cores)
        
        # Combine results
        combined_results = pd.concat(results, ignore_index=True)
        
        # Save the combined results
        combined_results.to_pickle("Simulations/combined_results.pkl")
        print("Combined results saved to Simulations/combined_results.pkl")
        
    except Exception as e:
        print(f"Error in main function: {str(e)}")
        traceback.print_exc()

if __name__ == "__main__":
    main()