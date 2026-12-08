#!/bin/bash

max_jobs=30

for idx in {0..539}; do
    python Simulations/3_multiple_script.py --index $idx --output_dir Simulations/temp_simulations/3_multiple_changes &
    # Wait if the number of running background jobs reaches max_jobs
    while [ "$(jobs -r | wc -l)" -ge "$max_jobs" ]; do
        sleep 1
    done
done

wait
echo "All simulations completed."

python Simulations/merge_simulations.py --input_dir Simulations/temp_simulations/3_multiple_changes --output_file Simulations/outputs/3_multiple_outputs.pkl

# Optionally, delete temporary simulation files
# rm -v Simulations/temp_simulations/3_multiple_changes/*.pkl
# echo "Temporary simulation files deleted."
