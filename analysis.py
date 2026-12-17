"""Aggregate every run under runs/ and produce the report figures + numbers.

Reads, per run dir, whatever exists:
  results.json  [{step, fid, f_mem, f_mem_ci:[lo,hi]}]   (FID / memorization curves)
  summary.json  {tau_gen, tau_mem}                         (written by evaluate.py)
  log.json      [{step, train_loss, test_loss, loss_gap, grad_norm, grad_var}]
  cfg.json      the Config the run was trained with         (authoritative n/dataset/lr)

Dir name convention: runs/<dataset>_<tag>_n<N>_s<seed>[_lr<LR>].

Outputs (to --out_dir, default figs/):
  fig1_taumem_vs_n.png   central claim: tau_mem vs n, our fitted slope vs paper's 300n, n_gm
  fig2_curves.png        FID(t) and f_mem(t)+CI for every baseline n
  fig3_rq1.png           RQ1: tau_mem shift + min-FID per intervention vs base-n256  (if any)
  fig4_rq2.png           RQ2: loss_gap / grad_var vs t with tau_mem marked
  summary_table.csv      one row per run

Run on the cluster inside the image, e.g.:
  apptainer exec --nv --bind /truenas:/truenas <IMAGE> \
    bash -lc "cd ~/memflow && python analysis.py"
(matplotlib only; no GPU needed.)
"""
import os
import re
import csv
import glob
import json
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAPER_SLOPE = 300.0            # tau_mem ~ 300*n in Bonnaire et al. (our reference line)
DIRNAME = re.compile(r"^(?P<ds>[a-z0-9]+)_(?P<tag>.+)_n(?P<n>\d+)_s(?P<seed>\d+)(?:_lr(?P<lr>[0-9.e-]+))?$")


def _load(path):
    try:
        return json.load(open(path))
    except Exception:
        return None


def discover(runs_dir):
    """Return a list of run records, each with whatever files were present."""
    runs = []
    for d in sorted(glob.glob(os.path.join(runs_dir, "*"))):
        if not os.path.isdir(d):
            continue
        name = os.path.basename(d)
        m = DIRNAME.match(name)
        results = _load(os.path.join(d, "results.json"))
        if results is None:
            continue                                   # nothing evaluated yet -> skip
        cfg = _load(os.path.join(d, "cfg.json")) or {}
        summ = _load(os.path.join(d, "summary.json")) or {}
        log = _load(os.path.join(d, "log.json")) or []
        # n / tag: prefer cfg.json, fall back to the dir name
        n = cfg.get("n_train") or (int(m.group("n")) if m else None)
        tag = cfg.get("tag") or (m.group("tag") if m else name)
        runs.append(dict(
            name=name, dir=d, tag=tag, n=n,
            dataset=cfg.get("dataset") or (m.group("ds") if m else "?"),
            lr=cfg.get("lr") or (m.group("lr") if m else None),
            results=sorted(results, key=lambda r: r["step"]),
            tau_gen=summ.get("tau_gen"), tau_mem=summ.get("tau_mem"),
            log=sorted(log, key=lambda r: r["step"]),
        ))
    return runs


def arr(results, key):
    return (np.array([r["step"] for r in results], float),
            np.array([r[key] for r in results], float))


def ci_bands(results):
    lo = np.array([r["f_mem_ci"][0] for r in results], float)
    hi = np.array([r["f_mem_ci"][1] for r in results], float)
    return lo, hi


# ----------------------------------------------------------------------------- tables
def summary_table(runs, out_dir):
    rows = []
    for r in runs:
        _, fid = arr(r["results"], "fid")
        min_fid = float(np.min(fid)) if len(fid) else None
        rows.append(dict(name=r["name"], tag=r["tag"], n=r["n"],
                         tau_gen=r["tau_gen"], tau_mem=r["tau_mem"],
                         min_fid=None if min_fid is None else round(min_fid, 2),
                         n_ckpts=len(r["results"])))
    path = os.path.join(out_dir, "summary_table.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["name", "tag", "n", "tau_gen", "tau_mem", "min_fid", "n_ckpts"])
        w.writeheader()
        w.writerows(rows)
    # pretty print
    print("\n=== runs ===")
    print(f"{'name':34} {'tag':6} {'n':>5} {'tau_gen':>9} {'tau_mem':>9} {'min_fid':>8}")
    for x in rows:
        print(f"{x['name']:34} {x['tag']:6} {str(x['n']):>5} "
              f"{str(x['tau_gen']):>9} {str(x['tau_mem']):>9} {str(x['min_fid']):>8}")
    return rows


# ------------------------------------------------------------------ Fig 1: tau_mem vs n
def fit_slope_through_origin(ns, taus):
    ns, taus = np.asarray(ns, float), np.asarray(taus, float)
    return float(np.sum(ns * taus) / np.sum(ns * ns))   # least squares, tau = slope*n


def fig_taumem_vs_n(runs, out_dir):
    base = [r for r in runs if r["tag"] == "base" and r["n"] and r["tau_mem"]]
    if len(base) < 2:
        print("[fig1] need >=2 baseline runs with tau_mem; skipping")
        return
    base.sort(key=lambda r: r["n"])
    ns = [r["n"] for r in base]
    taus = [r["tau_mem"] for r in base]
    slope = fit_slope_through_origin(ns, taus)

    # tau_gen reference (noisy): mean over baselines that have one
    tgs = [r["tau_gen"] for r in base if r["tau_gen"]]
    tau_gen_ref = float(np.mean(tgs)) if tgs else None
    n_gm = (tau_gen_ref / slope) if tau_gen_ref else None

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    xs = np.linspace(0, max(ns) * 1.1, 100)
    ax.plot(xs, slope * xs, "-", color="#1f77b4",
            label=f"our fit  tau_mem ≈ {slope:.0f}·n")
    ax.plot(xs, PAPER_SLOPE * xs, "--", color="#888",
            label=f"paper  tau_mem ≈ {PAPER_SLOPE:.0f}·n")
    ax.scatter(ns, taus, color="#1f77b4", zorder=5, s=50)
    for r in base:
        ax.annotate(f"n={r['n']}", (r["n"], r["tau_mem"]),
                    textcoords="offset points", xytext=(6, -10), fontsize=9)
    if tau_gen_ref:
        ax.axhline(tau_gen_ref, color="#d62728", lw=1, ls=":",
                   label=f"tau_gen ref ≈ {tau_gen_ref:.0f} (noisy)")
    if n_gm:
        ax.axvline(n_gm, color="#2ca02c", lw=1, ls=":",
                   label=f"n_gm ≈ {n_gm:.0f}")
    ax.set_xlabel("n (training-set size)")
    ax.set_ylabel("tau_mem (memorization onset, steps)")
    ax.set_title("Central claim: tau_mem grows linearly with n")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig1_taumem_vs_n.png"), dpi=140)
    plt.close(fig)

    print("\n=== tau_mem ∝ n ===")
    print(f"  points (n, tau_mem): {list(zip(ns, taus))}")
    print(f"  our slope           : {slope:.1f}   (paper {PAPER_SLOPE:.0f})")
    if tau_gen_ref:
        print(f"  tau_gen ref (mean)  : {tau_gen_ref:.0f}  [NOISY — FID is flat/jittery here]")
        print(f"  n_gm = tg/slope     : {n_gm:.0f}  (window opens only for n > n_gm)")
        pred = slope * 1024
        print(f"  n=1024 prediction   : tau_mem ≈ {pred:.0f}, window ≈ {pred - tau_gen_ref:.0f}")


# ------------------------------------------------------------- Fig 2: FID & f_mem curves
def fig_curves(runs, out_dir):
    base = sorted([r for r in runs if r["tag"] == "base" and r["n"]], key=lambda r: r["n"])
    if not base:
        print("[fig2] no baseline runs; skipping")
        return
    cmap = plt.cm.viridis(np.linspace(0, 0.85, len(base)))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
    for r, c in zip(base, cmap):
        s, fid = arr(r["results"], "fid")
        a1.plot(s, fid, "-o", ms=3, color=c, label=f"n={r['n']}")
        if r["tau_gen"]:
            a1.axvline(r["tau_gen"], color=c, lw=0.8, ls=":")
        s, fm = arr(r["results"], "f_mem")
        lo, hi = ci_bands(r["results"])
        a2.plot(s, fm, "-o", ms=3, color=c, label=f"n={r['n']}")
        a2.fill_between(s, lo, hi, color=c, alpha=0.15)
        if r["tau_mem"]:
            a2.axvline(r["tau_mem"], color=c, lw=0.8, ls="--")
    a1.set_title("FID vs step  (dotted = tau_gen)")
    a1.set_xlabel("step"); a1.set_ylabel("FID"); a1.grid(alpha=0.3); a1.legend(fontsize=8)
    a2.set_title("f_mem vs step  (band = 95% CI, dashed = tau_mem)")
    a2.set_xlabel("step"); a2.set_ylabel("f_mem"); a2.grid(alpha=0.3); a2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig2_curves.png"), dpi=140)
    plt.close(fig)


# --------------------------------------------------------------------- Fig 3: RQ1
def fig_rq1(runs, out_dir):
    base256 = next((r for r in runs if r["tag"] == "base" and r["n"] == 256), None)
    interventions = [r for r in runs if r["tag"] != "base" and r["n"] == 256]
    if base256 is None or not interventions:
        print("[fig3] need base-n256 + >=1 intervention at n=256; skipping (run Phase 2 first)")
        return
    items = [base256] + sorted(interventions, key=lambda r: r["tag"])
    tags = [r["tag"] for r in items]
    taumem = [r["tau_mem"] or 0 for r in items]
    minfid = [float(np.min(arr(r["results"], "fid")[1])) for r in items]
    x = np.arange(len(items))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6))
    colors = ["#888"] + ["#1f77b4"] * (len(items) - 1)
    a1.bar(x, taumem, color=colors)
    if base256.get("tau_mem"):
        a1.axhline(base256["tau_mem"], color="#888", ls="--", lw=1, label="base tau_mem")
    a1.set_xticks(x); a1.set_xticklabels(tags, rotation=30, ha="right")
    a1.set_ylabel("tau_mem (steps)")
    a1.set_title("RQ1: tau_mem shift (higher = window widened)")
    a1.legend(fontsize=8); a1.grid(alpha=0.3, axis="y")

    a2.bar(x, minfid, color=colors)
    a2.axhline(minfid[0], color="#888", ls="--", lw=1, label="base min-FID")
    a2.set_xticks(x); a2.set_xticklabels(tags, rotation=30, ha="right")
    a2.set_ylabel("min FID (lower = better)")
    a2.set_title("RQ1 guard: quality must not be hurt")
    a2.legend(fontsize=8); a2.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig3_rq1.png"), dpi=140)
    plt.close(fig)

    print("\n=== RQ1 (n=256, vs base) ===")
    b_tau, b_fid = base256.get("tau_mem"), minfid[0]
    for r, mf in zip(items[1:], minfid[1:]):
        dtau = (r["tau_mem"] - b_tau) if (r["tau_mem"] and b_tau) else None
        print(f"  {r['tag']:5}  tau_mem={str(r['tau_mem']):>7}  "
              f"Δtau_mem={str(dtau):>7}  min_fid={mf:6.2f} (Δ={mf - b_fid:+.2f})")


# --------------------------------------------------------------------- Fig 4: RQ2
def fig_rq2(runs, out_dir):
    have = [r for r in runs if r["log"]]
    if not have:
        print("[fig4] no log.json with diagnostics; skipping")
        return
    base = sorted([r for r in have if r["tag"] == "base" and r["n"]], key=lambda r: r["n"]) or have
    cmap = plt.cm.viridis(np.linspace(0, 0.85, len(base)))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
    for r, c in zip(base, cmap):
        s = np.array([x["step"] for x in r["log"]], float)
        lg = np.array([x.get("loss_gap", np.nan) for x in r["log"]], float)
        gv = np.array([x.get("grad_var", np.nan) for x in r["log"]], float)
        lbl = f"n={r['n']}" if r["tag"] == "base" else r["tag"]
        a1.plot(s, lg, "-", color=c, label=lbl)
        a2.plot(s, gv, "-", color=c, label=lbl)
        if r["tau_mem"]:
            a1.axvline(r["tau_mem"], color=c, lw=0.8, ls="--")
            a2.axvline(r["tau_mem"], color=c, lw=0.8, ls="--")
    a1.set_title("RQ2 candidate: loss_gap vs step  (dashed = tau_mem)")
    a1.set_xlabel("step"); a1.set_ylabel("test_loss − train_loss"); a1.grid(alpha=0.3); a1.legend(fontsize=8)
    a2.set_title("RQ2 candidate: grad_var vs step")
    a2.set_xlabel("step"); a2.set_ylabel("grad-norm variance"); a2.grid(alpha=0.3); a2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig4_rq2.png"), dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", default="runs")
    ap.add_argument("--out_dir", default="figs")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    runs = discover(args.runs_dir)
    if not runs:
        print(f"no evaluated runs under {args.runs_dir}/ (need results.json)")
        return
    print(f"found {len(runs)} evaluated run(s) under {args.runs_dir}/")
    summary_table(runs, args.out_dir)
    fig_taumem_vs_n(runs, args.out_dir)
    fig_curves(runs, args.out_dir)
    fig_rq1(runs, args.out_dir)
    fig_rq2(runs, args.out_dir)
    print(f"\nfigures written to {args.out_dir}/")


if __name__ == "__main__":
    main()
