# Run ledger

Legend: todo | running | done | failed. Claim a row (Owner + running) BEFORE you start;
commit results + flip to done when finished. Don't touch a row owned by someone else.

## Calibration — find LR + step budget
| id | n | lr | max_steps | owner | status | notes |
|----|---|----|-----------|-------|--------|-------|
| cal-n256-lr1e3 | 256 | 1e-3 | 60k | tomer | done | FID still falling, f_mem=0 — undertrained |
| cal-n256-lr1e2 | 256 | 1e-2 | 60k | tomer | running | does higher LR reach memorization + stay stable? |
| cal-n64-lr1e2  | 64  | 1e-2 | 60k | tomer | running | smallest n, fastest memorization |

## Phase 1 — baseline sweep (tau_mem ∝ n) — lr/steps TBD from calibration
| id | n | seed | owner | status | tau_gen | tau_mem | notes |
|----|---|------|-------|--------|---------|---------|-------|
| base-n64   | 64   | 0 | - | todo | | | |
| base-n128  | 128  | 0 | - | todo | | | |
| base-n256  | 256  | 0 | - | todo | | | |
| base-n512  | 512  | 0 | - | todo | | | |
| base-n1024 | 1024 | 0 | - | todo | | | |
| base-n2048 | 2048 | 0 | - | todo | | | |

## Phase 2 — RQ1 interventions (fixed n, one knob at a time, 3 seeds)
_fill once baseline lr/steps are set — one row per (intervention, n, seed)._

## Phase 3 — RQ2 signal
_analysis of phase 1-2 logs (loss_gap / grad_var vs tau_mem); no new training runs._
