"""Central configuration. Every field is overridable from the CLI (see parse_config)."""
from dataclasses import dataclass, field
import argparse
import torch


@dataclass
class Config:
    # ---- data ----
    data_root: str = "./data"
    image_size: int = 32
    channels: int = 1              # grayscale, like Bonnaire et al.
    n_train: int = 1024            # training-set size (the quantity we sweep)
    n_test: int = 2048             # held-out test images for FID / monitored loss
    data_seed: int = 0             # fixes WHICH n images form the subset (reproducible)
    dataset: str = "lfw"           # "lfw" (faces, default) | "celeba" | "cifar10"

    # ---- model (small U-Net, 3 resolution levels: 32 -> 16 -> 8) ----
    base_width: int = 32           # W; Bonnaire sweep is W in {8,16,32,48,64}

    # ---- diffusion ----
    timesteps: int = 1000
    beta_schedule: str = "linear"  # "linear" or "cosine"
    monitor_t: int = 10            # fixed timestep (~ t=0.01) for the logged loss

    # ---- training ----
    batch_size: int = 512          # effective batch = min(n_train, batch_size)
    lr: float = 1e-3
    momentum: float = 0.9          # SGD + momentum, as in the baseline
    max_steps: int = 300000
    seed: int = 0                  # training seed (optimization randomness)
    resume: bool = False           # continue from out_dir/resume.pt if it exists

    # ---- interventions (RQ1 knobs; all off = plain baseline) ----
    weight_decay: float = 0.0
    ema_decay: float = 0.0         # 0 disables EMA; e.g. 0.999 enables
    augment: bool = False          # horizontal-flip augmentation (effectively grows n)
    kinetic_lambda: float = 0.0    # simplified kinetic-energy regularizer weight
    bagging: bool = False          # resample the subset each step (bootstrap)

    # ---- logging / evaluation ----
    log_every: int = 500
    ckpt_every: int = 5000
    sample_steps: int = 50         # DDIM steps at evaluation
    n_eval_samples: int = 10000    # samples per checkpoint for FID / f_mem
    mem_k: float = 0.3333333333    # memorization NN-ratio threshold (Bonnaire: 1/3)

    out_dir: str = "./runs/exp"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def parse_config() -> "Config":
    """Build a Config and override any scalar field from the command line."""
    cfg = Config()
    p = argparse.ArgumentParser()
    for k, v in vars(cfg).items():
        if k == "device":
            continue
        if isinstance(v, bool):
            p.add_argument(f"--{k}", action="store_true")
        else:
            p.add_argument(f"--{k}", type=type(v), default=v)
    args = p.parse_args()
    for k, v in vars(args).items():
        setattr(cfg, k, v)
    return cfg
