#!/bin/bash

max_jobs=20

for idx in {0..449}; do
    python Simulations/1_control_script.py --index $idx --output_dir Simulations/temp_simulations/1_control &
    # Wait if the number of running background jobs reaches max_jobs
    while [ "$(jobs -r | wc -l)" -ge "$max_jobs" ]; do
        sleep 1
    done
done

wait
echo "All simulations completed."

python Simulations/merge_simulations.py --input_dir Simulations/temp_simulations/1_control --output_file Simulations/outputs/1_control_outputs.pkl

# Optionally, delete temporary simulation files
# rm -v Simulations/temp_simulations/1_control/*.pkl
# echo "Temporary simulation files deleted."
