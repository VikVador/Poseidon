# Moving to the root of the repository, whatever the current directory
cd "$(dirname "$0")/.."

# Preprocessing the states of NEMO into one array per split
cd scripts/
python -u run_dataset.py --config configs/dataset.yml

# Moving back to the root directory
cd ../

# Observing the queue
watch squeue --me
