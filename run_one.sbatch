#!/bin/bash
#SBATCH -p course
#SBATCH --qos=course_interactive
#SBATCH --gres=gpu:1
#SBATCH --exclude=hpc-node2
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=dicori@post.bgu.ac.il
set -e
N=${1:?usage: sbatch run_one.sbatch N [seed] [max_steps] [ckpt_every] [n_eval]}
SEED=${2:-0}; MAX=${3:-100000}; CKPT=${4:-5000}; NEVAL=${5:-2000}
CODE=/truenas/home/$USER/memflow
IMAGE=/truenas/sif_images/pytorch_cuda12.1_ngc.sif
OUT=$CODE/runs/lfw_base_n${N}_s${SEED}
/usr/bin/apptainer exec --nv --bind /truenas:/truenas "$IMAGE" bash -lc \
  "cd $CODE && python train.py --n_train $N --data_seed $SEED --max_steps $MAX --ckpt_every $CKPT --n_test 2048 --out_dir $OUT && python evaluate.py --out_dir $OUT --n_eval_samples $NEVAL"
echo "DONE n=$N seed=$SEED -> $OUT"
