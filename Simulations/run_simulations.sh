#!/bin/bash

# Example ranges for splitting the sims_table
# Adjust these values based on the size of your `sims_table`
LOWER_BOUNDS=(1 101 201 301 401 501 601)
UPPER_BOUNDS=(100 200 300 400 500 600 640)

# Iterate over the defined lower and upper bounds
for i in "${!LOWER_BOUNDS[@]}"; do
  lower=${LOWER_BOUNDS[i]}
  upper=${UPPER_BOUNDS[i]}

  # Run the R script with the current lower and upper bound
  Rscript Simulations/1-batches.R $lower $upper
done
