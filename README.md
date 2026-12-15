# memflow — Delaying Memorization in Small-Data Diffusion Models

A minimal, self-contained PyTorch scaffold to reproduce the Bonnaire et al. (NeurIPS 2025)
generalization window and run our project's experiments: cheap interventions on the
FID–f_mem frontier, and a sampling-free early-warning signal for memorization.

It is intentionally small and readable (one small DDPM U-Net on grayscale CelebA 32×32)
so the group fully understands every part for the presentation and report.

## The simulation plan

**Phase 0 — smoke test (minutes).** Run `train.py` for a few thousand steps on `n=256`,
then `evaluate.py` on one checkpoint. Goal: the whole pipeline runs end to end
(train → checkpoint → DDIM sample → FID + f_mem → plot). Fix bugs here, not in a sweep.

**Phase 1 — reproduce the window (the go/no-go).** Train the baseline for several `n`
(256, 1024, 4096) and read off `tau_gen` (min FID) and `tau_mem` (first step with
f_mem > 0). Success = a clear window, and `tau_mem` growing with `n`. This is the result
that everything else builds on.

**Phase 2 — RQ1 interventions.** For each cheap knob (augmentation, weight decay, EMA,
kinetic-energy regularizer, bagging), rerun at a fixed `n` and compare on the
**FID–f_mem Pareto frontier** (`plot.py` → `frontier.png`). A knob "counts" only if it
shifts the whole frontier, not if it just trades quality for less copying.

**Phase 3 — RQ2 sampling-free signal.** `train.py` already logs candidate signals every
`log_every` steps (gradient-norm variance `grad_var`, train/test loss gap `loss_gap`).
Check which one's rise leads or coincides with the measured `tau_mem` across ≥2 values of
`n` — that gives a stopping rule needing no generation. (Analysis: compare `log.json`
against `results.json`.)

## Files

| file | role |
|---|---|
| `config.py`    | all hyperparameters; every scalar is a CLI flag |
| `data.py`      | CelebA → grayscale 32×32; reproducible size-`n` subset (cached) |
| `model.py`     | small DDPM U-Net (32→16→8), ε-prediction |
| `diffusion.py` | β-schedule, training loss, fixed-`t` monitored loss, DDIM sampler |
| `metrics.py`   | `memorization_fraction` (NN-ratio < 1/3) and `fid` |
| `train.py`     | training loop + logging (loss@t, grad variance) + checkpoints + EMA |
| `evaluate.py`  | offline: per-checkpoint FID + f_mem → `results.json`, `summary.json` |
| `plot.py`      | window plots and the FID–f_mem frontier |
| `gen_configs.py` / `slurm/*.sbatch` | the (`n` × intervention × seed) sweep for SLURM |

## Running it

```bash
# 1. environment (on a login node with internet)
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
# pre-download InceptionV3 weights + CelebA once so compute nodes need no internet:
python -c "from torchvision.models import inception_v3,Inception_V3_Weights; inception_v3(weights=Inception_V3_Weights.DEFAULT)"
python -c "from config import Config; from data import build_tensors; build_tensors(Config())"

# 2. smoke test (Phase 0) — a tiny, fast run
python train.py --n_train 256 --max_steps 4000 --ckpt_every 2000 --n_eval_samples 1000 --out_dir runs/smoke
python evaluate.py --out_dir runs/smoke --n_eval_samples 1000

# 3. the sweep on the cluster
python gen_configs.py                       # writes configs.txt
sbatch --array=0-$(($(wc -l < configs.txt)-1)) slurm/train.sbatch
sbatch --array=0-$(($(wc -l < configs.txt)-1)) slurm/eval.sbatch   # after training finishes

# 4. figures for the presentation
python plot.py runs/n256_s0_base runs/n1024_s0_base runs/n4096_s0_base
```

## Notes / knobs

- **Compute.** Each run is one GPU. Start with a smaller `max_steps` (e.g. 50–100k) and
  `n_eval_samples=2000`; raise them once the window is visible. `tau_mem` grows with `n`,
  so large `n` needs more steps to reach memorization.
- **FID** uses torchvision's Inception (not the original FID inception), so absolute values
  differ from the paper — but they are consistent across our runs, which is what the
  comparison needs. Swap in `pytorch-fid`/`clean-fid` for paper-exact numbers.
- **Interventions** live as flags: `--augment --weight_decay 1e-4 --ema_decay 0.999
  --kinetic_lambda 0.01 --bagging`. The kinetic term is a simple proxy (penalizes
  ‖ε̂‖²); refine to a proper velocity formulation if you move to flow matching.
- **Cross-check.** For a faithful baseline you can compare numbers against the authors'
  repo: https://github.com/tbonnair/Why-Diffusion-Models-Don-t-Memorize
