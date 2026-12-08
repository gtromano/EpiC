#!/bin/bash

max_jobs=30

# Calculate the number of rows in the simulation table
# 10 reps * 1 beta * 1 gamma * 2 N * 5 T = 100
for idx in {0..99}; do
    python Simulations/4_control_ranging_T.py --index $idx --output_dir Simulations/temp_simulations/4_control_T &
    while [ "$(jobs -r | wc -l)" -ge "$max_jobs" ]; do
        sleep 1
    done
done

wait
echo "All T-ranging simulations completed."

python Simulations/merge_simulations.py --input_dir Simulations/temp_simulations/4_control_T --output_file Simulations/outputs/4_control_T_outputs.pkl

# Optionally, delete temporary simulation files
# rm -v Simulations/temp_simulations/4_control_T/*.pkl
# echo "Temporary simulation files deleted."