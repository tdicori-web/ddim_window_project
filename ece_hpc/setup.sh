#!/bin/bash
# One-time environment setup for memflow on ECE-HPC.
# Run it on a COMPUTE node (not the login shell):
#   srun -p shared_a5000 --gres=gpu:1 --cpus-per-task=8 --mem=16G --time=01:00:00 --pty bash
#   bash ece_hpc/setup.sh
set -e

IMAGE=/truenas/sif_images/pytorch_cuda12.6_ngc_conda_vscode.sif
CODE=/truenas/home/$USER/memflow
run () { /usr/bin/apptainer exec --nv --bind /truenas:/truenas --bind /scratch:/scratch "$IMAGE" bash -lc "$*"; }

echo "== 1. what the container already provides =="
run "python -c 'import torch, torchvision; print(\"torch\", torch.__version__, \"| torchvision\", torchvision.__version__, \"| cuda\", torch.cuda.is_available())'"

echo "== 2. install the few extra deps into ~/.local (persists in home) =="
run "python -m pip install --user --no-cache-dir scipy matplotlib"
# sanity: everything importable from the container python
run "python -c 'import torch, torchvision, numpy, scipy, matplotlib; print(\"imports OK\")'" \
  || { echo 'If scipy/matplotlib are NOT found, your container python ignores ~/.local.'; \
       echo 'Fallback: python -m venv --system-site-packages ~/memflow/venv && source ~/memflow/venv/bin/activate && pip install scipy matplotlib'; exit 1; }

echo "== 3. prefetch CelebA + InceptionV3 weights (needs internet) =="
run "cd $CODE && python -c 'from config import Config; from data import build_tensors; build_tensors(Config())'" \
  || echo '!! CelebA download failed (its Google-Drive source is often rate-limited). See README_ECE_HPC.md -> CelebA fallback.'
run "python -c 'from torchvision.models import inception_v3, Inception_V3_Weights; inception_v3(weights=Inception_V3_Weights.DEFAULT)'" \
  || echo '!! InceptionV3 weights download failed. Run this line where internet is available; the cache lives in ~/.cache and persists.'

echo "== setup finished =="
