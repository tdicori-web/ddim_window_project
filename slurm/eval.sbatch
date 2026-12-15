#!/bin/bash
#SBATCH --job-name=memdiff-eval
#SBATCH --array=0-5                 # same N as training
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/eval_%A_%a.out

# module load cuda
# source activate memflow
set -e
mkdir -p logs

# derive each run's out_dir from its config line (the token after --out_dir)
CFG=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" configs.txt)
OUT=$(echo "$CFG" | sed -n 's/.*--out_dir \([^ ]*\).*/\1/p')
echo "task $SLURM_ARRAY_TASK_ID -> eval $OUT"

python evaluate.py --out_dir "$OUT"
