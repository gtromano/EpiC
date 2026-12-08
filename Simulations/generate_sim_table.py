import pandas as pd
import itertools
import numpy as np

def generate_table(reps, combined_grid, grid, default_values, change_params=None):
    # Get lengths of each grid
    n_combined = len(next(iter(combined_grid.values())))
    n_grid = len(next(iter(grid.values())))
    
    # Calculate total rows
    num_rows = reps * n_combined * n_grid
    
    # Initialize dataframe with default columns
    ret = pd.DataFrame({
        "reps": np.repeat(range(1, reps + 1), n_combined * n_grid),
        "beta": np.nan,
        "gamma": np.nan,
        "N": np.nan
    })
    
    # Add combined grid parameters
    for key, values in combined_grid.items():
        ret[key] = np.tile(np.repeat(values, n_grid), reps)
    
    # Add grid parameters
    for key, values in grid.items():
        ret[key] = np.tile(values, reps * n_combined)
    
    # Add default values
    for key, value in default_values.items():
        ret[key] = [value] * num_rows
    
    # Add change parameters if provided
    if change_params:
        change_df = pd.DataFrame(list(itertools.product(*change_params.values())), columns=change_params.keys())
        ret = ret.merge(change_df, how='cross')
    
    return ret