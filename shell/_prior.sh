# Moving to the root of the repository, whatever the current directory
cd "$(dirname "$0")/.."

# Launching the training of the diffusion prior on the whole training period
cd experiments/prior/
python -u train.py --config configs/train.yml

# Moving back to the root directory
cd ../../

# Observing the queue
watch squeue --me
