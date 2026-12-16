"""Offline evaluation: for every checkpoint in a run dir, sample via DDIM and
compute FID (quality) and f_mem (memorization). Writes results.json, from which
tau_gen = argmin FID and tau_mem = first step where f_mem is
significantly > 0 (lower bound of its bootstrap CI, f_mem_ci[0], is > 0).

Example:
    python evaluate.py --out_dir runs/n1024_s0_base
"""
import os
import glob
import json
import torch

from config import parse_config, Config
from data import build_tensors
from model import UNet
from diffusion import Diffusion
from metrics import memorization_fraction, fid


def _load_run_cfg(cfg):
    """Pull the data/model params the run was trained with, so eval matches."""
    path = os.path.join(cfg.out_dir, "cfg.json")
    if os.path.exists(path):
        saved = json.load(open(path))
        for k in ("n_train", "n_test", "data_seed", "image_size", "channels",
                  "base_width", "timesteps", "beta_schedule", "dataset"):
            if k in saved:
                setattr(cfg, k, saved[k])
    return cfg


def evaluate(cfg):
    cfg = _load_run_cfg(cfg)
    dev = cfg.device
    xtr, xte = build_tensors(cfg)
    diff = Diffusion(cfg).to(dev)
    shape = (cfg.channels, cfg.image_size, cfg.image_size)

    results = []
    for ck in sorted(glob.glob(os.path.join(cfg.out_dir, "ckpt_*.pt"))):
        step = int(os.path.basename(ck).split("_")[1].split(".")[0])
        model = UNet(cfg).to(dev)
        model.load_state_dict(torch.load(ck, map_location=dev))
        model.eval()

        gen = []
        with torch.no_grad():
            for i in range(0, cfg.n_eval_samples, 256):
                b = min(256, cfg.n_eval_samples - i)
                gen.append(diff.ddim_sample(model, b, shape, cfg.sample_steps, dev).cpu())
        gen = torch.cat(gen)

        f_mem, ci = memorization_fraction(gen, xtr, k=cfg.mem_k)
        fid_val = fid(gen, xte, dev)
        rec = dict(step=step, fid=fid_val, f_mem=f_mem, f_mem_ci=list(ci))
        results.append(rec)
        print(rec, flush=True)
        json.dump(results, open(os.path.join(cfg.out_dir, "results.json"), "w"), indent=2)

        # --- visual record for the report: a sample grid, and the most-memorized
        #     generated samples paired with their nearest TRAINING image. Never fatal. ---
        try:
            import torchvision.utils as vutils
            from metrics import nn_ratio_and_index
            vutils.save_image(gen[:16], os.path.join(cfg.out_dir, f"samples_{step:07d}.png"),
                              nrow=4, normalize=True, value_range=(-1, 1))
            ratios, nn_idx = nn_ratio_and_index(gen, xtr)
            order = torch.argsort(ratios)[:8]                    # 8 closest-to-a-train-image
            pairs = []
            for j in order:
                pairs.append(gen[int(j)])                        # generated
                pairs.append(xtr[int(nn_idx[int(j)])])           # its nearest training image
            vutils.save_image(torch.stack(pairs),
                              os.path.join(cfg.out_dir, f"memorized_{step:07d}.png"),
                              nrow=2, normalize=True, value_range=(-1, 1))
        except Exception as e:
            print("sample-grid save skipped:", e, flush=True)

    if results:
        tau_gen = min(results, key=lambda r: r["fid"])["step"]
        mem_steps = [r["step"] for r in results if r["f_mem_ci"][0] > 0]
        tau_mem = min(mem_steps) if mem_steps else None
        summary = dict(tau_gen=tau_gen, tau_mem=tau_mem)
        json.dump(summary, open(os.path.join(cfg.out_dir, "summary.json"), "w"), indent=2)
        print("SUMMARY", summary, flush=True)
    return results


if __name__ == "__main__":
    evaluate(parse_config())
