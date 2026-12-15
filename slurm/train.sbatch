#!/bin/bash
#SBATCH --job-name=memdiff-train
#SBATCH --array=0-5                 # set to 0-(N-1); N = lines in configs.txt
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=logs/train_%A_%a.out

# --- adjust to your cluster's module/conda setup ---
# module load cuda
# source activate memflow
set -e
mkdir -p logs

# pick the config line for this array task (1-indexed sed)
CFG=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" configs.txt)
echo "task $SLURM_ARRAY_TASK_ID -> $CFG"

python train.py $CFG
