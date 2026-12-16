# Run ledger & division of labor

SLURM limits each person to **one running job at a time** (course_interactive QOS), so we
parallelize across **people**: each owns a disjoint set of runs and executes them serially.

**Protocol:** `git pull` → set your name + `running` on a row you own → run it → when it
finishes, commit `runs/<dir>/results.json`+`summary.json`+`logs/<id>_*.out`, fill `tau_gen`/
`tau_mem`, flip to `done` → `git push`. **Never touch a row owned by someone else.**

Owners: **dicori** (Tomer) and **partner** (← replace with the partner's username).
Common settings for every run below: `dataset=celeba, lr=1e-2, 100k steps, ckpt 5000, n_eval 2000, seed 0`.
Command shape:
```
sbatch -J mf_<id> -o logs/<id>_%j.out run_one.sbatch <n> 0 100000 5000 2000 1e-2 celeba <tag> "<extra flags>"
```
Status: `todo` | `running` | `done` | `failed`

---

## Calibration (done, on LFW)
lr=1e-3 was undertrained; **lr=1e-2 chosen**: n=256 gave tau_gen=35k, FID≈40 (vs 218 at 1e-3),
f_mem just emerging at 60k → use **100k steps**; tau_mem ∝ n ⇒ sweep stays at **n ≤ 512**.

## GATE — do this FIRST  (owner: dicori)
Validates the zip-loader AND that lr=1e-2 reaches memorization on CelebA. Phase 2 compares
against this baseline, so it must be `done` + f_mem rising before interventions start.
| id | n | tag | owner | status | notes |
|----|---|-----|-------|--------|-------|
| cf-n256 | 256 | base | dicori | done | PASSED: f_mem significant from 50k, 0.0225 at 100k. = baseline n256. 3k-step smoke (job 26998, tag `smoke`) done: crops OK, FID 293, f_mem 0 |
```
sbatch -J mf_cf-n256 -o logs/cf-n256_%j.out run_one.sbatch 256 0 100000 5000 2000 1e-2 celeba
```

## Phase 1 — baseline sweep (tau_mem ∝ n)
tag defaults to `base`; no extra flags.
| id | n | owner | status | tau_gen | tau_mem |
|----|---|-------|--------|---------|---------|
| base-n64  | 64  | dicori  | done | 80000 | 15000 |
| base-n128 | 128 | dicori  | running (job 27209) | | |
| base-n256 | 256 | dicori  | done (= cf-n256) | 25000 (*) | 50000 |
| base-n512 | 512 | dicori  | todo (queued in chain; 160k steps, `--resume`, ~3 jobs) | | |

tau_mem = first checkpoint with f_mem_ci[0] > 0.
(*) 25k is the first local FID minimum (57.4), before memorization onset. The global argmin, which
`summary.json` reports, is 85k (54.6). base-n64's 80000 is the global argmin.

```
sbatch -J mf_base-n<N> -o logs/base-n<N>_%j.out run_one.sbatch <N> 0 100000 5000 2000 1e-2 celeba
```
**base-n512 exception:** 160k steps (to pass tau_mem) is ~8.6h of training, over the 4h wall, so
`chain_baselines.sh` resubmits it with `--resume` until `summary.json` exists (~3 jobs, max 4):
```
sbatch -J mf_base-n512 -o logs/base-n512_%j.out run_one.sbatch 512 0 160000 5000 2000 1e-2 celeba base "--resume"
```

## Phase 2 — RQ1 interventions (n=256, one knob each; AFTER the gate passes)
RQ1 reframed: since tau_gen is constant, *widening the window ≡ DELAYING tau_mem*. Per intervention,
measure the shift in tau_mem vs base-n256 AND check tau_gen / FID is not hurt. Hyperparams are
first-pass — tune later. First pass: seed 0. (See `docs/paper_comparison.md` for why we measure
tau_mem, not absolute width.)
| id | tag | extra flags | owner | status |
|----|-----|-------------|-------|--------|
| wd  | wd  | `--weight_decay 1e-4`   | dicori  | todo |
| ema | ema | `--ema_decay 0.999`     | dicori  | todo |
| aug | aug | `--augment`             | partner | todo |
| kin | kin | `--kinetic_lambda 0.01` | partner | todo |
| bag | bag | `--bagging`             | partner | todo |
```
# example (weight decay):
sbatch -J mf_wd -o logs/wd_%j.out run_one.sbatch 256 0 100000 5000 2000 1e-2 celeba wd "--weight_decay 1e-4"
```

## Phase 2b — verification at scale (capstone; needs train.py resume)
The sweep n (64–256) sit BELOW n_gm ≈ 333, so no window exists there — this is expected, not a bug
(see `docs/paper_comparison.md`). To show window-widening DIRECTLY, run the RQ1 winner + a baseline at
**n = 1024** (> n_gm; window ≈ 207k) with resume + self-resubmitting jobs to ~400k steps (unattended,
~2–3 days each). A full 2–4M-step faithful run is NOT feasible here and is not needed.
| id | n | tag | owner | status |
|----|---|-----|-------|--------|
| verify-base-n1024      | 1024 | base          | - | todo (after RQ1 winner is known) |
| verify-winner-n1024    | 1024 | `<winner tag>`| - | todo (after RQ1 winner is known) |

## Phase 3 — RQ2 (no new training runs)
Analyze `loss_gap` / `grad_var` (in the logs) vs the measured `tau_mem` across all phase-1/2 runs.

---

## Ownership summary
- **dicori:** `cf-n256` (gate), `base-n64`, `base-n128`, `base-n512`, `wd`, `ema`
- **partner:** `aug`, `kin`, `bag`

Each person runs their list serially (1-job limit). After phase 2, the 1–2 interventions that
widen the window get 2 extra seeds (`seed 1`, `seed 2`) for error bars — split those then.
