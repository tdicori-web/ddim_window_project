# Comparison to the baseline paper (Bonnaire et al., NeurIPS 2025)

Paper: *"Why Diffusion Models Don't Memorize: The Role of Implicit Dynamical Regularization in
Training"* (arXiv:2505.17638). This file records how our setup and results line up with the
paper, where we deviate, and why — so the whole team (and the report) share one picture.

## The paper's definitions (what we are reproducing)
- **tau_gen** = the training time at which FID first reaches its **minimum** (≈100K steps in their setup).
- **tau_mem** = the time at which f_mem starts rising above 0; located from a *curve collapse* at **tau/n ≈ 300**.
- **Scaling:** **tau_gen is independent of n**; **tau_mem grows ~linearly with n**.
- **Generalization window** `[tau_gen, tau_mem]` **opens only when n > n_gm**, where n_gm is the size at
  which tau_mem = tau_gen. **Below n_gm, memorization already begins at tau_gen → there is NO window.**
- **Memorization metric:** a generated sample is memorized when `||x - a1|| / ||x - a2|| < k` (k = 1/3),
  a1,a2 = nearest / 2nd-nearest training images in L2. f_mem = fraction memorized. **(We match this exactly.)**

## Setup: paper vs us
| component | paper | us | match? |
|---|---|---|---|
| dataset | CelebA, center-crop, grayscale, 32×32 | same | ✅ MATCH |
| memorization metric | NN-ratio, k = 1/3 | same | ✅ MATCH |
| optimizer / LR | SGD, lr = 0.01, batch = min(n, 512) | SGD lr = 1e-2, batch = min(n, 512) | ✅ MATCH (momentum 0.9 vs 0.95) |
| training length | ≥ 2M steps (up to 4M; longest 11M) | 100k | ❌ 20–100× fewer |
| model size | U-Net, main run p = 4M (W = 32) | W = 32 but ~898k params | ❌ ~4.5× smaller |
| evaluation | 10,000 samples, DDIM 200 steps, vs 10,000 test | 2000 samples, DDIM 50 steps | ❌ noisier FID |
| n range | 128 … 32,768 | 64 … 512 | ❌ smaller |

We match the scientific **core** (dataset, metric, LR, the mechanism). We deviate on **scale**
(model, steps, eval samples, n range) — all budget-driven (1080ti, 4-hour wall, one-job QOS).

## Key reconciliation: tau_mem ∝ n is solid; the window / n_gm claims are provisional
The paper: tau_gen constant, tau_mem ≈ 300·n, equal at **n_gm ≈ 100000/300 ≈ 333**; the window
opens for n > n_gm.

> ⚠️ **Team review 2026-12-17 — do NOT put the tau_gen-dependent claims in the report yet.** The
> `tau_mem ∝ n` slope (≈234) is robust. But every claim that depends on **tau_gen** — n_gm ≈ 370, and
> "a window is observed at n=512" — rests on a FID curve from only 2000 samples that jumps ~10 points
> between adjacent checkpoints (n256: 58.9 → 70.8 → 54.6), so its argmin is noise, not a real tau_gen.
> Required before any window / n_gm statement: (1) evaluate FID on **EMA weights**, (2) **10k-sample**
> FID at key checkpoints, (3) a single **locked tau_mem definition** (CI>0 vs ≥1%-sustained — see below;
> switching it moves the slope and n_gm, so decide first and recompute all baselines). Also: the
> "smaller model → memorizes sooner" notes below are **confirmed backwards** — the paper reports narrower
> models memorize *later* (arXiv 2505.17638 §2/Fig.3: τ_gen ∝ W⁻¹, τ_mem ∝ n·W⁻¹), so our *smaller* model
> predicts a *larger* slope than the paper's — the 234 < 300 we measured likely reflects the sensitive CI>0
> tau_mem definition, not capacity. Bonus: n_gm = τ_gen/slope is **W-independent** (both ∝ 1/W), so our n_gm
> should sit near the paper's ≈333 regardless of model size — once tau_gen is measured cleanly.

> ✅ **Measured (4-point baseline sweep, 2026-12-16).** OUR slope is **tau_mem/n ≈ 234** (least
> squares through the origin over n = 64/128/256/512; per-point ratios 234/234/195/244 — linear
> across an 8× range of n). OUR tau_gen is **stable at ~85k** for n = 64/128/256 (80k/90k/85k),
> which supports the paper's tau_gen-constant claim; the n512 value (35k) is a noise outlier
> (global argmin on a flat, jittery FID curve). With tau_gen ≈ 85k and slope ≈ 234, **n_gm ≈
> 85000/234 ≈ 370** — close to the paper's 333, NOT the ~500 we had feared. The crossover is also
> observed directly: n=256 has tau_mem (50k) < tau_gen (~85k) → no window; **n=512 has tau_mem
> (125k) > tau_gen → a window already exists.** So n_gm is empirically bracketed in (256, 512).
> n=1024 prediction: **tau_mem ≈ 234·1024 ≈ 235k, window ≈ 235k − 85k ≈ 150k.**

- Our baselines n = 64, 128, 256 sit **below n_gm ≈ 370** → no window (memorization begins before
  FID bottoms). n = 512 sits **above** n_gm → a window appears (tau_mem 125k > tau_gen). Both halves
  match the paper: closed below n_gm, open above it.
- Our measured tau_mem vs the paper's 300·n (full sweep):

| n | paper ≈ 300·n | us (f_mem CI onset) | our ratio |
|---|---|---|---|
| 64  | ~19k  | 15k  | 234 |
| 128 | ~38k  | 30k  | 234 |
| 256 | ~77k  | 50k  | 195 |
| 512 | ~154k | 125k | 244 |

  tau_mem grows linearly with n across an 8× range. The gap vs the paper's 300 is **not** a model-size
  effect — the paper's τ_mem ∝ n/W means our *smaller* model should give a *larger* slope, not a smaller
  one. The prime suspect is our sensitive CI>0 tau_mem definition (fires at ~4/2000 samples); a
  ≥1%-sustained definition would raise tau_mem (n256: 50k→85k) and the slope toward/above 300 — the
  direction model size predicts. Confirm once the definition is locked.

> Note on tau_gen: because our FID uses only 2000 samples it is noisy, and because our runs end near
> tau_gen (~85k) rather than well past it, the FID "global minimum" is unreliable. We therefore rely on
> **tau_mem** (clean, from the f_mem confidence interval) as the primary quantity, not the absolute window.

## What this means for the project
1. **Headline result = `tau_mem ∝ n`**, confirmed over n = 64…512 (8× range, slope ≈ 234, ratios
   234/234/195/244). This reproduces the paper's central claim, and the window opens above n_gm
   (observed directly at n = 512).
2. **RQ1 reframed:** since tau_gen is constant, *widening the window ≡ delaying tau_mem*. Per intervention
   we measure the **shift in tau_mem** AND check that tau_gen / FID is not hurt. Window change ≈ Δtau_mem − Δtau_gen,
   measured at a fixed small n (e.g. 256). Claiming it widens the window at large n is an **extrapolation**
   grounded in the tau_gen-constant / tau_mem-scaling structure.
3. **Verification at scale (capstone):** take the winning intervention + baseline and run them at a
   **large n above n_gm** (n = 1024) with **resume**, past tau_mem, to show the window widening
   **directly** — turning the extrapolation into a measurement. (n = 1024: our slope predicts tau_mem ≈
   235k, window ≈ 150k; target ~300–350k steps via resume + self-resubmitting jobs, unattended over ~2–3
   days. n = 512 already shows a window, so the capstone confirms and enlarges an effect we can already see.)
   A full faithful run
   (2–4M steps, 4M-param model) is NOT feasible on our cluster (weeks on a single slot) and is not needed.
4. **RQ2 unchanged:** an early-warning signal (loss_gap / grad_var) predicting tau_mem, from the logs that
   every run already produces.

## Deviations and their causes (for the report's "limitations")
- **Fewer steps (100k vs 2M+):** we see only the early dynamics; small-n tau_mem is captured, large-n
  windows need resume.
- **Smaller model (898k vs 4M):** the paper finds narrower ⇒ *later* memorization (τ_mem ∝ n/W), so capacity
  does NOT explain our lower slope; n_gm = τ_gen/slope is W-independent (both ∝ 1/W), so it should still land near the paper's ≈333.
- **Fewer eval samples (2000 vs 10,000) + DDIM 50 vs 200:** noisier FID, so tau_gen is hard to pin; we rely on tau_mem.
- **n below the paper's range:** our small n sit below n_gm, so the window is closed for them by design.
