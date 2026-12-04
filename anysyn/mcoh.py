"""Matching Coherence (MCoh)."""
import itertools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    def __init__(self, kind, in_ch, dim=128):
        super().__init__()
        conv, pool = (nn.Conv3d, nn.AdaptiveAvgPool3d) if kind == "3d" else (nn.Conv2d, nn.AdaptiveAvgPool2d)
        widths = [in_ch, 64, 128, 128] if kind == "latent" else [in_ch, 16, 32, 64, 128]
        layers = []
        for i in range(len(widths) - 1):
            stride = 1 if kind == "latent" and i == 0 else 2
            layers += [conv(widths[i], widths[i + 1], 3, stride=stride, padding=1),
                       nn.GroupNorm(8, widths[i + 1]), nn.SiLU()]
        self.f = nn.Sequential(*layers, pool(1), nn.Flatten(), nn.Linear(widths[-1], dim))

    def forward(self, x):
        return F.normalize(self.f(x), dim=-1)


class Matcher(nn.Module):
    """One encoder per modality. kind: "2d" images, "latent" 2D latents, "3d" volumes.

    Inputs are (B, M, C, *spatial).
    """

    def __init__(self, kind, n_mod, in_ch):
        super().__init__()
        self.enc = nn.ModuleList(Encoder(kind, in_ch) for _ in range(n_mod))
        self.log_s = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def forward(self, x):
        return torch.stack([enc(x[:, m]) for m, enc in enumerate(self.enc)], dim=1)


def train_matcher(x, kind, steps=4000, seed=0, device="cuda"):
    """Contrastive training on real training samples x: matching modalities of one sample are positives."""
    torch.manual_seed(seed)
    n_mod = x.shape[1]
    net = Matcher(kind, n_mod, x.shape[2]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda k: min(1.0, (k + 1) / 100) * 0.5 * (1 + math.cos(math.pi * min(1.0, k / steps))))
    batch = min(32 if kind == "3d" else 128, len(x))
    flips = {"3d": (3, 4, 5), "2d": (4,), "latent": ()}[kind]
    pairs = list(itertools.permutations(range(n_mod), 2))
    target = torch.arange(batch, device=device)
    for _ in range(steps):
        xb = x[torch.randint(0, len(x), (batch,))].to(device).float()
        for axis in flips:
            flip = torch.rand(batch, device=device) < 0.5
            xb[flip] = xb[flip].flip(axis)
        z = net(xb)
        s = net.log_s.clamp(max=math.log(100.0)).exp()
        loss = sum(F.cross_entropy(s * z[:, i] @ z[:, j].T, target) for i, j in pairs) / len(pairs)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    return net.eval().requires_grad_(False)


@torch.no_grad()
def embed(net, x, batch=32, device="cuda"):
    return torch.cat([net(x[k:k + batch].to(device).float()).cpu() for k in range(0, len(x), batch)])


def correlation(z, pairs):
    """Centered correlation of the embeddings of each modality pair; z is (N, M, d)."""
    z = z.double() - z.double().mean(0, keepdim=True)
    return torch.stack([(z[:, i] * z[:, j]).sum() / ((z[:, i] ** 2).sum() * (z[:, j] ** 2).sum()).sqrt()
                        for i, j in pairs])


def mcoh(gen, real, batch, pairs=None):
    """gen, real: (N, M, d) embeddings of generated samples and of the real reference pool.

    pairs defaults to all modality pairs. For completion, pass the (observed, generated) pairs.
    """
    pairs = pairs or list(itertools.combinations(range(gen.shape[1]), 2))

    def rho(z):
        return torch.stack([correlation(g, pairs) for g in z.split(batch) if len(g) == batch])

    return float((rho(gen) / rho(real).mean(0)).mean())
