# Moving to the root of the repository, whatever the current directory
cd "$(dirname "$0")/.."

# Sampling the posterior of a checkpoint given idealized satellite observations (name of the checkpoint as argument)
cd experiments/posterior/
python -u diagnostics.py --config configs/diagnostics.yml --checkpoint "$1"

# Moving back to the root directory
cd ../../

# Observing the queue
watch squeue --me
