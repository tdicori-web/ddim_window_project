"""Generate configs.txt: one line of train.py args per run.
Each line becomes one SLURM array task.

Phase 1 (reproduction / go-no-go): baseline across dataset sizes and seeds.
Phase 2 (RQ1 interventions): toggles on a fixed n.
"""

lines = []

# ---- Phase 1: reproduce the window; confirm tau_mem grows with n ----
for n in (256, 1024, 4096):
    for seed in (0, 1):
        lines.append(f"--n_train {n} --seed {seed} --out_dir runs/n{n}_s{seed}_base")

# ---- Phase 2: interventions at n=1024 (uncomment when Phase 1 reproduces) ----
INTERVENTIONS = {
    "aug":  "--augment",
    "wd":   "--weight_decay 1e-4",
    "ema":  "--ema_decay 0.999",
    "kin":  "--kinetic_lambda 0.01",
    "bag":  "--bagging",
}
for name, flag in INTERVENTIONS.items():
    for seed in (0, 1):
        lines.append(f"--n_train 1024 --seed {seed} {flag} --out_dir runs/n1024_s{seed}_{name}")

with open("configs.txt", "w") as f:
    f.write("\n".join(lines) + "\n")
print(f"wrote configs.txt with {len(lines)} runs (array 0-{len(lines) - 1})")
