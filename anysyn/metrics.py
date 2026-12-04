import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from skimage.metrics import structural_similarity
from torchmetrics.functional.image import structural_similarity_index_measure
from torchmetrics.image.fid import NoTrainInceptionV3

MRI_SLICES = slice(32, 94, 2)  # 31 axial slices of a 128-slice volume


# ---- feature extractors (uint8 images, (N, 3, H, W)) ----

def inception(weights=None):
    return NoTrainInceptionV3("inception-v3-compat", ["2048"], antialias=True,
                              feature_extractor_weights_path=weights)


class RadImageNet(nn.Module):
    """ResNet-50 with the RadImageNet weights."""

    def __init__(self, weights):
        super().__init__()
        self.backbone = nn.Sequential(*list(torchvision.models.resnet50().children())[:9])
        self.load_state_dict(torch.load(weights, map_location="cpu"))

    def forward(self, x):
        x = x.float()[:, [2, 1, 0]] / 255 * 2 - 1
        return self.backbone(F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)).flatten(1)


@torch.inference_mode()
def extract(net, images, batch=64, device="cuda"):
    net = net.eval().to(device)
    return np.concatenate([net(images[i:i + batch].to(device)).float().cpu().numpy()
                           for i in range(0, len(images), batch)])


def mri_to_images(volumes):
    """(N, D, H, W) in [-1, 1] -> (N * 31, 3, H, W) uint8."""
    x = ((volumes[:, MRI_SLICES].clamp(-1, 1) + 1) * 127.5).to(torch.uint8)
    return x.flatten(0, 1)[:, None].repeat(1, 3, 1, 1)


def to_inception_size(images):
    x = F.interpolate(images.float(), size=(299, 299), mode="bilinear", align_corners=False)
    return x.round().clamp(0, 255).to(torch.uint8)


# ---- generation ----

def fid(real, gen):
    a, b = np.asarray(real, np.float64), np.asarray(gen, np.float64)
    ca, cb = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    w, u = np.linalg.eigh(cb)
    root = (u * np.sqrt(w.clip(0))) @ u.T
    mid = root @ ca @ root
    eig = np.linalg.eigvalsh((mid + mid.T) / 2)
    d = a.mean(0) - b.mean(0)
    return float(d @ d + np.trace(ca) + np.trace(cb) - 2 * np.sqrt(eig.clip(0)).sum())


def _sqdist(a, b):
    return np.maximum((a * a).sum(1)[:, None] + (b * b).sum(1)[None] - 2 * a @ b.T, 0)


def precision_recall(real, gen, k=3):
    """Improved precision and recall, in percent."""
    a, b = np.asarray(real, np.float64), np.asarray(gen, np.float64)
    aa, bb, ab = _sqdist(a, a), _sqdist(b, b), _sqdist(a, b)
    np.fill_diagonal(aa, np.inf)
    np.fill_diagonal(bb, np.inf)
    ra = np.partition(aa, k - 1, axis=1)[:, k - 1]
    rb = np.partition(bb, k - 1, axis=1)[:, k - 1]
    return 100 * (ab <= ra[:, None]).any(0).mean(), 100 * (ab <= rb[None]).any(1).mean()


def mri_precision_recall(real, gen, k=3, seeds=range(9400, 9420)):
    """real, gen: (N, 31, d) slice features. Each draw takes one slice from each third of every volume."""
    scores = []
    for seed in seeds:
        sets = []
        for side, feats in enumerate((real, gen)):
            rng = random.Random(seed * 100 + side * 10 + 3)
            sets.append(np.concatenate(
                [v[[rng.randrange(0, 11), rng.randrange(11, 21), rng.randrange(21, 31)]] for v in feats]))
        scores.append(precision_recall(*sets, k=k))
    return tuple(np.mean(scores, axis=0))


def coherence(digits):
    """digits: (N, M) labels predicted by the modality classifiers."""
    return 100 * float((digits == digits[:, :1]).all(1).float().mean())


# ---- completion ----

def volume_ssim_psnr(real, gen):
    """Volumes (D, H, W) in [-1, 1], as numpy arrays."""
    ssim = structural_similarity(real, gen, data_range=2.0)
    psnr = 10 * np.log10(4.0 / (np.mean((real - gen) ** 2) + 1e-12))
    return float(ssim), float(psnr)


def image_ssim_psnr(real, gen):
    """Images (N, 3, H, W) in [-1, 1]."""
    a, b = (real.clamp(-1, 1) + 1) / 2, (gen.clamp(-1, 1) + 1) / 2
    mse = ((a - b) ** 2).flatten(1).mean(1)
    psnr = (10 * torch.log10(1 / mse.clamp_min(1e-10))).mean()
    return float(structural_similarity_index_measure(b, a, data_range=1.0)), float(psnr)


def depth_delta1(real, gen, valid):
    """Depth maps in metres; no scale or shift is fitted."""
    a, b = real.clamp_min(1e-3), gen.clamp_min(1e-3)
    return float((torch.maximum(a / b, b / a)[valid] < 1.25).float().mean())


def normal_mae(real, gen, valid):
    """Unit normals (N, 3, H, W); mean angular error in degrees."""
    cos = (real * gen).sum(1).clamp(-1, 1)
    return float(torch.rad2deg(torch.acos(cos))[valid].mean())


def completion_coherence(digits, labels):
    """digits: (N, K) labels predicted for the generated modalities; labels: (N,) true digits."""
    return 100 * float((digits == labels[:, None]).float().mean())
