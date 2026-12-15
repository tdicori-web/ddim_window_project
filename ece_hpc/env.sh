# Source this on a COMPUTE node for interactive work:
#   source ece_hpc/env.sh
#   in_container "python -c 'import torch; print(torch.cuda.is_available())'"
export IMAGE=/truenas/sif_images/pytorch_cuda12.6_ngc_conda_vscode.sif
export CODE=/truenas/home/$USER/memflow

in_container () {
  /usr/bin/apptainer exec --nv \
    --bind /truenas:/truenas \
    --bind /scratch:/scratch \
    "$IMAGE" bash -lc "$*"
}
