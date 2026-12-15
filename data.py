"""LFW faces (default) or CIFAR-10 -> grayscale 32x32, reproducible subset of size n.
LFW has no native split, so train and held-out reference are DISJOINT slices of one
seeded permutation. Tensors cached so SLURM jobs don't re-decode."""
import os
import torch
from torchvision import datasets, transforms

LFW_ROOT = "/truenas/courses/ml_intro_2026/datasets/lfw-all"
CIFAR_ROOT = "/truenas/courses/ml_intro_2026/datasets"


def _tf(image_size, face_crop):
    ops = []
    if face_crop:
        ops.append(transforms.CenterCrop(128))   # LFW: crop to the centered face
    ops += [transforms.Resize(image_size), transforms.Grayscale(1),
            transforms.ToTensor(), transforms.Normalize([0.5], [0.5])]
    return transforms.Compose(ops)


def _lfw(cfg):
    cache = os.path.join(cfg.data_root,
        f"cache_lfw_{cfg.image_size}_{cfg.n_train}_{cfg.n_test}_{cfg.data_seed}.pt")
    if os.path.exists(cache):
        d = torch.load(cache)
        return d["xtr"], d["xte"]
    ds = datasets.ImageFolder(LFW_ROOT, transform=_tf(cfg.image_size, True))
    g = torch.Generator().manual_seed(cfg.data_seed)
    perm = torch.randperm(len(ds), generator=g)
    tr = perm[:cfg.n_train]
    te = perm[cfg.n_train:cfg.n_train + cfg.n_test]
    xtr = torch.stack([ds[int(i)][0] for i in tr])
    xte = torch.stack([ds[int(i)][0] for i in te])
    os.makedirs(cfg.data_root, exist_ok=True)
    torch.save({"xtr": xtr, "xte": xte}, cache)
    return xtr, xte


def _cifar(split, n, seed, cfg):
    cache = os.path.join(cfg.data_root, f"cache_cifar_{split}_{cfg.image_size}_{n}_{seed}.pt")
    if os.path.exists(cache):
        return torch.load(cache)
    ds = datasets.CIFAR10(CIFAR_ROOT, train=(split == "train"), download=False,
                          transform=_tf(cfg.image_size, False))
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(ds), generator=g)[:n]
    x = torch.stack([ds[int(i)][0] for i in idx])
    torch.save(x, cache)
    return x


def build_tensors(cfg):
    """Return (x_train, x_test) in [-1,1], disjoint. Shapes (n_train|n_test, C, H, W)."""
    if getattr(cfg, "dataset", "lfw") == "cifar10":
        return (_cifar("train", cfg.n_train, cfg.data_seed, cfg),
                _cifar("test", cfg.n_test, cfg.data_seed, cfg))
    return _lfw(cfg)
