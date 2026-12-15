# Running memflow on ECE-HPC (BGU)

Tailored to the ECE-HPC cluster from the official guides. Read this once; then the
three scripts (`setup.sh`, `smoke.sh`, `run.sbatch`) do the work.

## What's in the toolkit

- **Access.** Portal `https://ece-hpc.bgu.ac.il` (needs BGU VPN or campus network), log in
  with BGU credentials. A browser terminal is at **Clusters -> ECE HPC Cluster Shell Access**;
  SSH works too (`ssh <user>@ece-hpc.bgu.ac.il`). Interactive apps: JupyterLab, VSCode, PyCharm.
- **How compute runs.** Every job runs **inside an Apptainer container** (a `.sif` image in
  `/truenas/sif_images/`). The image `pytorch_cuda12.6_ngc_conda_vscode.sif` ships CUDA +
  PyTorch + torchvision, so we use it directly and only add `scipy`/`matplotlib`.
- **Scheduler = SLURM.** Jobs queue and run when a GPU frees up. Submit with `sbatch`, test
  interactively with `srun --pty bash`, or use the graphical **Jobs -> Job Composer**.
- **Three storage areas:**
  - `/truenas/home/$USER` — code, envs, results to keep. Backed up, has a **quota**.
  - `/truenas/projects/<group>` — large shared datasets/weights (request from admin).
  - `/scratch/$USER/$SLURM_JOB_ID` — fast local disk for checkpoints during a job.
    **Not backed up, wiped weekly.** Write checkpoints here, copy results out at the end.
- **GPU partitions** (all QoS=normal): `shared_a5000` (A5000 24GB, recommended default),
  `shared_a6000` (A6000 48GB, 2-day wall), `shared_3090`, `shared_rtx6000`,
  `shared_titan_rtx`, `shared` (mixed, fastest queue). Our model is tiny (32x32) so any
  24GB GPU is plenty; we default to `shared_a5000`.
- **QoS=normal limits:** max **2 GPUs/job**, **2 jobs running**, **20 submitted**,
  **1-day wall** (2 days on a6000). Our sweep is 16 runs — fine, they run 2 at a time.

## Setup — do this once

**1. Get the code onto the cluster.** Upload `memflow.zip` via the portal **Files** menu into
`/truenas/home/$USER/`, then in the shell:
```bash
cd ~ && unzip memflow.zip        # -> /truenas/home/$USER/memflow
chmod +x memflow/ece_hpc/*.sh
```

**2. Start an interactive GPU session and run setup:**
```bash
srun -p shared_a5000 --gres=gpu:1 --cpus-per-task=8 --mem=16G --time=01:00:00 --pty bash
cd ~/memflow
bash ece_hpc/setup.sh
```
This checks torch/CUDA, installs `scipy`+`matplotlib` into `~/.local`, and prefetches CelebA +
InceptionV3 weights (both cached in home, so compute nodes need no internet later).

**3. Smoke test (Phase 0)** — prove the whole pipeline runs end to end:
```bash
bash ece_hpc/smoke.sh
```
You should see FID + f_mem numbers. If yes, the environment is ready.

## The sweep

```bash
cd ~/memflow
python gen_configs.py                                        # writes configs.txt (16 runs)
sbatch --array=0-$(($(wc -l < configs.txt)-1))%2 ece_hpc/run.sbatch
squeue -u $USER                                              # watch the queue
```
`run.sbatch` trains + evaluates each run on `/scratch` and copies the small `log.json` /
`results.json` / `summary.json` back to `~/memflow/runs/<name>/`. When jobs finish:
```bash
bash -c 'source ece_hpc/env.sh; in_container "cd $CODE && python plot.py runs/n256_s0_base runs/n1024_s0_base runs/n4096_s0_base"'
```

## Gotchas (from the guides)

- **Partition names are case-sensitive:** `shared_a5000`, not `Shared_A5000`.
- **Never request >2 GPUs** on QoS=normal — the job sits in the queue forever.
- **Install packages inside the container** (we do), never against the host python.
- **Don't leave results on `/scratch`** — it is wiped weekly; `run.sbatch` copies them to home.
- **CelebA fallback:** torchvision downloads CelebA from Google Drive, which is often rate-limited.
  If step 2 fails on CelebA, download `img_align_celeba` manually once into
  `~/memflow/data/celeba/`, or point `--data_root /truenas/projects/<group>/celeba` at a copy,
  and re-run. The grayscale 32x32 subset is then cached and tiny.
- **If `scipy`/`matplotlib` still aren't found** after `pip install --user`, your container python
  ignores `~/.local`; use the venv fallback printed by `setup.sh`.
- Help: `ece-hpc@bgu.ac.il`.
