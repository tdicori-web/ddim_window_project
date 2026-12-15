#!/bin/bash
# The sweep on ECE-HPC. One array task per line in configs.txt.
# It trains to fast /scratch, evaluates there, and copies only the small JSON
# results back to home (scratch is wiped weekly, home has a quota).
#
# Submit (from /truenas/home/$USER/memflow, after smoke.sh passes):
#   python gen_configs.py
#   sbatch --array=0-$(($(wc -l < configs.txt)-1))%2 ece_hpc/run.sbatch
#
#SBATCH --job-name=memflow
#SBATCH --partition=shared_a5000      # 8x RTX A5000 24GB, recommended default; or "shared" for fastest queue
#SBATCH --qos=normal
#SBATCH --gres=gpu:1                   # QoS=normal allows up to 2 GPUs/job, 2 jobs running
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00              # max wall time on this partition
#SBATCH --array=0-15%2                 # %2 = at most 2 tasks at once (respects the 2-jobs limit)
#SBATCH --output=/truenas/home/%u/memflow/logs/%x_%A_%a.out
#SBATCH --error=/truenas/home/%u/memflow/logs/%x_%A_%a.err
set -e
export PATH=/usr/bin:/bin:/usr/sbin:/sbin:$PATH

IMAGE=/truenas/sif_images/pytorch_cuda12.6_ngc_conda_vscode.sif
CODE=/truenas/home/$USER/memflow
mkdir -p "$CODE/logs"

# the config line for this array task
CFG=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$CODE/configs.txt")
RUN=$(echo "$CFG" | sed -n 's/.*--out_dir \([^ ]*\).*/\1/p')   # e.g. runs/n1024_s0_base

# train + eval on fast local scratch, then copy the small results to home
SCRATCH=/scratch/$USER/$SLURM_JOB_ID
mkdir -p "$SCRATCH/out"
CFG=$(echo "$CFG" | sed "s#--out_dir [^ ]*#--out_dir $SCRATCH/out#")
echo "[task $SLURM_ARRAY_TASK_ID] $CFG"

/usr/bin/apptainer exec --nv \
  --bind /truenas:/truenas --bind /scratch:/scratch \
  "$IMAGE" bash -lc "
    cd $CODE
    python train.py $CFG
    python evaluate.py --out_dir $SCRATCH/out --n_eval_samples 4000
  "

DEST="$CODE/$RUN"
mkdir -p "$DEST"
cp "$SCRATCH"/out/log.json "$SCRATCH"/out/results.json "$SCRATCH"/out/summary.json "$DEST"/ 2>/dev/null || true
rm -rf "$SCRATCH"
echo "results -> $DEST"
