#!/bin/bash
# Phase-0 smoke test: a tiny end-to-end run to prove the pipeline works on the
# cluster BEFORE launching the sweep. Run on a COMPUTE node, after setup.sh:
#   srun -p shared_a5000 --gres=gpu:1 --cpus-per-task=8 --mem=16G --time=00:30:00 --pty bash
#   bash ece_hpc/smoke.sh
set -e

IMAGE=/truenas/sif_images/pytorch_cuda12.1_ngc.sif
CODE=/truenas/home/$USER/memflow
SCRATCH=/truenas/home/$USER/memflow/runs/smoke
mkdir -p "$SCRATCH/out"
run () { /usr/bin/apptainer exec --nv --bind /truenas:/truenas --bind /scratch:/scratch "$IMAGE" bash -lc "$*"; }

run "cd $CODE && python train.py --n_train 256 --max_steps 4000 --ckpt_every 2000 --log_every 500 --out_dir $SCRATCH/out"
run "cd $CODE && python evaluate.py --out_dir $SCRATCH/out --n_eval_samples 1000"

echo "== smoke results =="
cat "$SCRATCH/out/results.json"
echo
echo "If you see FID + f_mem numbers above, the whole pipeline works. Clean up with: rm -rf $SCRATCH"
