"""The two measurements of this literature: memorization fraction and FID."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Memorization fraction (Bonnaire et al. / Yoon et al.)
# A generated sample counts as memorized when  ||x - a1|| / ||x - a2|| < k,
# where a1, a2 are its nearest and second-nearest TRAINING images in L2 pixel
# space. f_mem = fraction of generated samples that are memorized. k = 1/3.
# ---------------------------------------------------------------------------
@torch.no_grad()
def memorization_fraction(gen, train, k=1.0 / 3.0, bootstrap=1000, chunk=256):
    g = gen.flatten(1).float()
    tr = train.flatten(1).float()
    ratios = []
    for i in range(0, g.size(0), chunk):
        d = torch.cdist(g[i:i + chunk], tr)                 # (b, M)
        d2, _ = torch.topk(d, 2, dim=1, largest=False)      # two nearest
        ratios.append(d2[:, 0] / (d2[:, 1] + 1e-12))
    r = torch.cat(ratios)
    mem = (r < k).float()
    f_mem = mem.mean().item()
    # bootstrap 95% CI
    idx = torch.randint(0, mem.size(0), (bootstrap, mem.size(0)))
    bs = mem[idx].mean(dim=1)
    lo, hi = torch.quantile(bs, torch.tensor([0.025, 0.975])).tolist()
    return f_mem, (lo, hi)


@torch.no_grad()
def nn_ratio_and_index(gen, train, chunk=256):
    """Per generated sample: (NN-ratio d1/d2, index of its nearest TRAINING image).
    Used to pull out the most-memorized samples for a visual (generated | nearest-train)."""
    g = gen.flatten(1).float()
    tr = train.flatten(1).float()
    ratios, idx = [], []
    for i in range(0, g.size(0), chunk):
        d = torch.cdist(g[i:i + chunk], tr)
        vals, ind = torch.topk(d, 2, dim=1, largest=False)
        ratios.append(vals[:, 0] / (vals[:, 1] + 1e-12))
        idx.append(ind[:, 0])
    return torch.cat(ratios), torch.cat(idx)


# ---------------------------------------------------------------------------
# FID with torchvision InceptionV3 features.
# NOTE: this uses torchvision's inception, not the original FID inception, so
# absolute numbers differ slightly from papers. It is consistent within our own
# runs, which is what the baseline/intervention COMPARISON needs. For exact
# comparability to the literature, swap in `pytorch-fid` or `clean-fid`.
# ---------------------------------------------------------------------------
class _Inception(nn.Module):
    def __init__(self, device):
        super().__init__()
        from torchvision.models import inception_v3, Inception_V3_Weights
        m = inception_v3(weights=Inception_V3_Weights.DEFAULT, aux_logits=True)
        m.fc = nn.Identity()          # expose the 2048-d pooled features
        self.m = m.eval().to(device)
        self.device = device

    @torch.no_grad()
    def feats(self, x):               # x in [-1, 1], (N, 1 or 3, H, W)
        if x.size(1) == 1:
            x = x.repeat(1, 3, 1, 1)
        x = (x + 1) / 2
        x = F.interpolate(x, size=299, mode="bilinear", align_corners=False)
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device)[None, :, None, None]
        std = torch.tensor([0.229, 0.224, 0.225], device=x.device)[None, :, None, None]
        return self.m((x - mean) / std)


def _stats(feats):
    f = feats.cpu().numpy()
    return f.mean(axis=0), np.cov(f, rowvar=False)


@torch.no_grad()
def fid(gen, real, device, batch=128):
    import scipy.linalg
    net = _Inception(device)

    def all_feats(data):
        out = []
        for i in range(0, data.size(0), batch):
            out.append(net.feats(data[i:i + batch].to(device)))
        return torch.cat(out)

    mg, cg = _stats(all_feats(gen))
    mr, cr = _stats(all_feats(real))
    diff = mg - mr
    covmean, _ = scipy.linalg.sqrtm(cg @ cr, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff @ diff + np.trace(cg + cr - 2 * covmean))
