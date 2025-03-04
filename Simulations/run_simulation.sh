#!/bin/bash
for idx in {0..7}; do
    python Simulations/run_simulation.py --index $idx --output_dir Simulations/temp_simulations &
done
wait
echo "All simulations completed."


python Simulations/merge_simulations.py --input_dir Simulations/temp_simulations --output_file Simulations/combined_results.pkl

# Delete all pickle files in the temp_simulations folder
# rm -v Simulations/temp_simulations/*.pkl
# echo "Temporary simulation files deleted."
