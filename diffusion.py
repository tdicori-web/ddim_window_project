"""DDPM forward process, training loss, and a deterministic DDIM sampler."""
import math
import torch
import torch.nn.functional as F


def make_betas(schedule, T):
    if schedule == "linear":
        return torch.linspace(1e-4, 0.02, T)
    if schedule == "cosine":
        s = 0.008
        steps = torch.arange(T + 1) / T
        ac = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
        ac = ac / ac[0]
        betas = 1 - (ac[1:] / ac[:-1])
        return betas.clamp(1e-5, 0.999)
    raise ValueError(schedule)


class Diffusion:
    def __init__(self, cfg):
        self.T = cfg.timesteps
        self.betas = make_betas(cfg.beta_schedule, self.T)
        self.alphas = 1.0 - self.betas
        self.abar = torch.cumprod(self.alphas, dim=0)   # alpha-bar_t

    def to(self, device):
        for k in ("betas", "alphas", "abar"):
            setattr(self, k, getattr(self, k).to(device))
        return self

    def q_sample(self, x0, t, eps):
        ab = self.abar[t][:, None, None, None]
        return ab.sqrt() * x0 + (1 - ab).sqrt() * eps

    def loss(self, model, x0, return_pred=False):
        """Standard eps-prediction denoising loss at random timesteps."""
        b = x0.size(0)
        t = torch.randint(0, self.T, (b,), device=x0.device)
        eps = torch.randn_like(x0)
        xt = self.q_sample(x0, t, eps)
        pred = model(xt, t)
        mse = F.mse_loss(pred, eps)
        return (mse, pred) if return_pred else mse

    @torch.no_grad()
    def loss_at_t(self, model, x0, t_const):
        """Monitored denoising loss at a FIXED small timestep (~ t=0.01)."""
        b = x0.size(0)
        t = torch.full((b,), t_const, device=x0.device, dtype=torch.long)
        eps = torch.randn_like(x0)
        xt = self.q_sample(x0, t, eps)
        return F.mse_loss(model(xt, t), eps)

    @torch.no_grad()
    def ddim_sample(self, model, n, shape, steps, device):
        """Deterministic DDIM sampling (eta=0)."""
        seq = torch.linspace(self.T - 1, 0, steps).round().long().to(device)
        x = torch.randn(n, *shape, device=device)
        for i in range(len(seq)):
            t = int(seq[i].item())
            tt = torch.full((n,), t, device=device, dtype=torch.long)
            ab = self.abar[t]
            eps = model(x, tt)
            x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1, 1)
            if i < len(seq) - 1:
                ab_next = self.abar[int(seq[i + 1].item())]
                x = ab_next.sqrt() * x0 + (1 - ab_next).sqrt() * eps
            else:
                x = x0
        return x
