"""Plots for the presentation/report:
  1) FID and f_mem vs training step for one or more runs (the window).
  2) The FID-vs-f_mem Pareto frontier (baseline vs interventions).

Example:
    python plot.py runs/n256_s0_base runs/n1024_s0_base runs/n4096_s0_base
"""
import os
import sys
import json
import matplotlib.pyplot as plt


def load(run):
    res = json.load(open(os.path.join(run, "results.json")))
    res.sort(key=lambda r: r["step"])
    return res


def plot_window(runs):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for run in runs:
        r = load(run)
        steps = [x["step"] for x in r]
        ax1.plot(steps, [x["fid"] for x in r], marker="o", label=os.path.basename(run))
        ax2.plot(steps, [x["f_mem"] for x in r], marker="o", label=os.path.basename(run))
    ax1.set_xlabel("training step"); ax1.set_ylabel("FID"); ax1.set_title("Quality"); ax1.legend()
    ax2.set_xlabel("training step"); ax2.set_ylabel("f_mem"); ax2.set_title("Memorization"); ax2.legend()
    fig.tight_layout()
    fig.savefig("window.png", dpi=150)
    print("wrote window.png")


def plot_frontier(runs):
    """Each run contributes points (f_mem, FID) across checkpoints; the lower-left
    envelope is its achievable frontier."""
    fig, ax = plt.subplots(figsize=(6, 5))
    for run in runs:
        r = load(run)
        ax.plot([x["f_mem"] for x in r], [x["fid"] for x in r],
                marker="o", linestyle="-", label=os.path.basename(run))
    ax.set_xlabel("f_mem (memorization)"); ax.set_ylabel("FID (lower = better)")
    ax.set_title("Accuracy-vs-memorization frontier"); ax.legend()
    fig.tight_layout()
    fig.savefig("frontier.png", dpi=150)
    print("wrote frontier.png")


if __name__ == "__main__":
    runs = sys.argv[1:]
    if not runs:
        print("usage: python plot.py <run_dir> [run_dir ...]"); sys.exit(1)
    plot_window(runs)
    plot_frontier(runs)
