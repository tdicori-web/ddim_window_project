"""Train one run. Logs train/test loss at a fixed small t, gradient-norm variance
(a candidate sampling-free signal), and writes periodic checkpoints for offline eval.

Example:
    python train.py --n_train 1024 --seed 0 --out_dir runs/n1024_s0_base
    python train.py --n_train 1024 --seed 0 --augment --out_dir runs/n1024_s0_aug
"""
import os
import json
import copy
import torch

from config import parse_config
from data import build_tensors
from model import UNet, count_params
from diffusion import Diffusion


def ema_update(ema, model, decay):
    with torch.no_grad():
        for pe, pm in zip(ema.parameters(), model.parameters()):
            pe.mul_(decay).add_(pm, alpha=1 - decay)


# Fields that may legitimately differ between the first job and a resumed one.
RESUME_MAY_DIFFER = ("device", "resume", "out_dir", "data_root", "max_steps",
                     "sample_steps", "n_eval_samples", "mem_k")


def save_resume(path, cfg, model, ema, opt, next_step, log, gn_window):
    """Full training state. Written atomically: a job killed mid-write keeps the old file."""
    state = dict(cfg=dict(vars(cfg)), next_step=next_step, model=model.state_dict(),
                 ema=ema.state_dict() if ema is not None else None,
                 opt=opt.state_dict(), log=log, gn_window=gn_window,
                 rng_cpu=torch.get_rng_state(),
                 rng_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)


def load_resume(path, cfg, model, ema, opt):
    """Restore everything in place; returns (next_step, log, gn_window)."""
    st = torch.load(path, map_location="cpu")        # RNG states must stay on the CPU
    diff = {k: (st["cfg"].get(k), v) for k, v in vars(cfg).items()
            if k not in RESUME_MAY_DIFFER and st["cfg"].get(k) != v}
    if diff:
        raise ValueError(f"resume config mismatch (saved, requested): {diff}")
    model.load_state_dict(st["model"])
    if ema is not None:
        ema.load_state_dict(st["ema"])
    opt.load_state_dict(st["opt"])
    torch.set_rng_state(st["rng_cpu"])
    if st["rng_cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["rng_cuda"])
    return st["next_step"], st["log"], st["gn_window"]


def train(cfg):
    os.makedirs(cfg.out_dir, exist_ok=True)
    resume_path = os.path.join(cfg.out_dir, "resume.pt")
    json.dump({k: v for k, v in vars(cfg).items() if k != "device"},
              open(os.path.join(cfg.out_dir, "cfg.json"), "w"), indent=2)
    torch.manual_seed(cfg.seed)
    dev = cfg.device

    xtr, xte = build_tensors(cfg)
    xtr, xte = xtr.to(dev), xte.to(dev)

    model = UNet(cfg).to(dev)
    diff = Diffusion(cfg).to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=cfg.lr,
                          momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    ema = copy.deepcopy(model) if cfg.ema_decay > 0 else None
    print(f"params={count_params(model):,}  n_train={cfg.n_train}  device={dev}", flush=True)

    bs = min(cfg.n_train, cfg.batch_size)
    log, gn_window, step = [], [], 0
    if cfg.resume and os.path.exists(resume_path):
        step, log, gn_window = load_resume(resume_path, cfg, model, ema, opt)
        print(f"resumed at step {step}", flush=True)
    while step <= cfg.max_steps:
        if cfg.bagging:
            idx = torch.randint(0, xtr.size(0), (bs,), device=dev)        # bootstrap resample
        else:
            idx = torch.randperm(xtr.size(0), device=dev)[:bs]
        x0 = xtr[idx]
        if cfg.augment and torch.rand(1).item() < 0.5:
            x0 = torch.flip(x0, dims=[3])                                 # horizontal flip

        mse, pred = diff.loss(model, x0, return_pred=True)
        loss = mse + cfg.kinetic_lambda * pred.pow(2).mean()             # kinetic-energy proxy
        opt.zero_grad()
        loss.backward()
        # total grad norm (no clipping: huge max_norm) -> a cheap per-step signal
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1e18).item()
        opt.step()
        if ema is not None:
            ema_update(ema, model, cfg.ema_decay)

        gn_window = (gn_window + [gn])[-cfg.log_every:]

        if step % cfg.log_every == 0:
            n_mon = min(2048, xtr.size(0))
            ltr = diff.loss_at_t(model, xtr[:n_mon], cfg.monitor_t).item()
            lte = diff.loss_at_t(model, xte, cfg.monitor_t).item()
            gvar = float(torch.tensor(gn_window).var().item()) if len(gn_window) > 1 else 0.0
            rec = dict(step=step, train_loss=ltr, test_loss=lte,
                       loss_gap=lte - ltr, grad_norm=gn, grad_var=gvar)
            log.append(rec)
            print(rec, flush=True)
            json.dump(log, open(os.path.join(cfg.out_dir, "log.json"), "w"))

        if step % cfg.ckpt_every == 0:
            sd = (ema if ema is not None else model).state_dict()
            torch.save(sd, os.path.join(cfg.out_dir, f"ckpt_{step:07d}.pt"))
            save_resume(resume_path, cfg, model, ema, opt, step + 1, log, gn_window)

        step += 1

    print("done", flush=True)


if __name__ == "__main__":
    train(parse_config())
