#!/bin/bash

max_jobs=20

for idx in {0..539}; do
    python Simulations/run_simulation.py --index $idx --output_dir Simulations/temp_simulations &
    # Wait if the number of running background jobs reaches max_jobs
    while [ "$(jobs -r | wc -l)" -ge "$max_jobs" ]; do
        sleep 1
    done
done

wait
echo "All simulations completed."

python Simulations/merge_simulations.py --input_dir Simulations/temp_simulations --output_file Simulations/combined_results.pkl

# Optionally, delete temporary simulation files
# rm -v Simulations/temp_simulations/*.pkl
# echo "Temporary simulation files deleted."
