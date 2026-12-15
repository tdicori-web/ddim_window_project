# ddim_window_project — Claude Code guide

BGU Generative-AI final project: reproduce & extend Bonnaire et al. (NeurIPS 2025,
"Why Diffusion Models Don't Memorize"). We study the **generalization window** between
`tau_gen` (min FID) and `tau_mem` (memorization onset) in small-data diffusion, and test
(RQ1) cheap interventions that widen it, and (RQ2) a sampling-free early-warning signal for
`tau_mem`. Full plan: `docs/ROADMAP.md`. Run ledger: `docs/RUNS.md`. Team workflow: `docs/WORKFLOW.md`.

## Repo map
- `train.py` — one run. CLI flags = Config fields (`config.py`). Interventions:
  `--weight_decay --ema_decay --augment --kinetic_lambda --bagging`. Logs diagnostics
  (`loss_gap`, `grad_norm`, `grad_var`) to `log.json`+stdout; saves `ckpt_*.pt` every `--ckpt_every`.
- `evaluate.py --out_dir <run>` — per ckpt: DDIM sample -> FID + f_mem -> `results.json`,
  `summary.json` (`tau_gen`, `tau_mem`).
- `data.py` — LFW faces (default), grayscale 32x32, DISJOINT train/reference. CIFAR fallback.
- `run_one.sbatch` — cluster job (train+eval). `status.sh` — progress.
- `metrics.py` — f_mem (NN-ratio k=1/3, pixel L2, bootstrap CI) + FID (torchvision InceptionV3).

## Cluster recipe (ECE-HPC @ BGU) — hard-won, follow exactly
- Batch jobs ONLY (interactive `srun` dies on VPN drop).
- `-p course --qos=course_interactive --gres=gpu:1 --exclude=hpc-node2 --cpus-per-task=8 --mem=16G --time=04:00:00`
  - Generic `gpu:1` only; a typed `gpu:1080ti:1` is rejected by a buggy submit filter (reads "1080" as a count).
- Image: `/truenas/sif_images/pytorch_cuda12.1_ngc.sif` (torch 2.1 — runs on the 1080ti nodes;
  the torch-2.5 images drop sm_61 and fail there). Run: `apptainer exec --nv --bind /truenas:/truenas <IMAGE> bash -lc "cd <code> && python ..."`.
- Data: `/truenas/courses/ml_intro_2026/datasets/lfw-all` (local, no download). apptainer exists on compute nodes only, not login.
- One config: `sbatch -J mf_<id> -o logs/<id>_%j.out run_one.sbatch <N> <seed> <max_steps> <ckpt_every> <n_eval> <lr>`
- Monitor: `bash status.sh`. Jobs email dicori@post.bgu.ac.il on finish.

## Open calibration (2026-12-15)
At lr=1e-3, n=256, 60k steps: FID still falling (tau_gen>60k), f_mem=0 (tau_mem not reached) —
undertrained. We are raising LR (testing lr=1e-2) to compress the timescale so the full n-sweep
reaches memorization inside the 4h wall. TODO: add train resume for runs beyond one wall; and
`evaluate._load_run_cfg` should also restore `dataset` once a dataset flag is added.

## Workflow (multi-person)
Pull -> claim a `docs/RUNS.md` row (owner + status) -> run on the cluster -> commit
`results.json`/`summary.json`/logs + flip the row to done -> push. Never take a row someone owns.
`*.pt` and `data/` are gitignored; `results.json`, `summary.json`, `logs/` are tracked.
