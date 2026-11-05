# Moving to the root of the repository, whatever the current directory
cd "$(dirname "$0")/.."

# Launching the training of the diffusion prior, on the partition given as argument (ia or gpu)
cd experiments/prior/
python -u train.py --config configs/train-${1:-ia}.yml

# Moving back to the root directory
cd ../../

# Observing the queue
watch squeue --me
