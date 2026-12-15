"""A small DDPM U-Net for 32x32 grayscale, 3 resolution levels (32 -> 16 -> 8).

Input:  x_t  [B, C=1, 32, 32]  and timestep  t  [B]
Output: eps-hat [B, C=1, 32, 32]  (predicted noise)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class ResBlock(nn.Module):
    def __init__(self, cin, cout, temb):
        super().__init__()
        self.norm1 = nn.GroupNorm(min(8, cin), cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.emb = nn.Linear(temb, cout)
        self.norm2 = nn.GroupNorm(min(8, cout), cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb(F.silu(temb))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class Down(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.op = nn.Conv2d(c, c, 3, stride=2, padding=1)

    def forward(self, x):
        return self.op(x)


class Up(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.op = nn.ConvTranspose2d(c, c, 4, stride=2, padding=1)

    def forward(self, x):
        return self.op(x)


class UNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        W = cfg.base_width
        c1, c2, c3 = W, 2 * W, 3 * W
        temb = 4 * W
        self.W = W
        self.temb_mlp = nn.Sequential(nn.Linear(W, temb), nn.SiLU(), nn.Linear(temb, temb))
        self.in_conv = nn.Conv2d(cfg.channels, c1, 3, padding=1)
        # encoder
        self.e1 = ResBlock(c1, c1, temb)   # 32, c1
        self.d1 = Down(c1)                 # 32 -> 16
        self.e2 = ResBlock(c1, c2, temb)   # 16, c2
        self.d2 = Down(c2)                 # 16 -> 8
        self.e3 = ResBlock(c2, c3, temb)   # 8, c3
        # bottleneck
        self.mid = ResBlock(c3, c3, temb)  # 8, c3
        # decoder (with skip connections)
        self.u2 = Up(c3)                   # 8 -> 16, c3
        self.de2 = ResBlock(c3 + c2, c2, temb)
        self.u1 = Up(c2)                   # 16 -> 32, c2
        self.de1 = ResBlock(c2 + c1, c1, temb)
        self.out = nn.Sequential(
            nn.GroupNorm(min(8, c1), c1), nn.SiLU(),
            nn.Conv2d(c1, cfg.channels, 3, padding=1),
        )

    def forward(self, x, t):
        temb = self.temb_mlp(timestep_embedding(t, self.W))
        h = self.in_conv(x)
        h1 = self.e1(h, temb)
        h = self.d1(h1)
        h2 = self.e2(h, temb)
        h = self.d2(h2)
        h3 = self.e3(h, temb)
        h = self.mid(h3, temb)
        h = self.u2(h)
        h = self.de2(torch.cat([h, h2], dim=1), temb)
        h = self.u1(h)
        h = self.de1(torch.cat([h, h1], dim=1), temb)
        return self.out(h)


def count_params(model):
    return sum(p.numel() for p in model.parameters())
