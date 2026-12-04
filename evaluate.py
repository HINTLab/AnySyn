"""Metrics on saved samples.

MRI:  float arrays (N, M, D, H, W) in [-1, 1].
2D:   uint8 arrays (N, M, 3, H, W).
"""
import argparse

import numpy as np
import torch

from anysyn import mcoh, metrics


def generation(args):
    real, gen = torch.from_numpy(np.load(args.real)), torch.from_numpy(np.load(args.gen))
    mri = real.dtype != torch.uint8
    inception = metrics.inception(args.inception)
    radimagenet = metrics.RadImageNet(args.radimagenet) if mri else None
    for m in range(real.shape[1]):
        if mri:
            r, g = metrics.mri_to_images(real[:, m]), metrics.mri_to_images(gen[:, m])
            fr, fg = (metrics.extract(radimagenet, x).reshape(-1, 31, 2048) for x in (r, g))
            precision, recall = metrics.mri_precision_recall(fr, fg)
            fid = metrics.fid(metrics.extract(inception, r), metrics.extract(inception, g))
        else:
            r, g = metrics.to_inception_size(real[:, m]), metrics.to_inception_size(gen[:, m])
            fr, fg = metrics.extract(inception, r), metrics.extract(inception, g)
            precision, recall = metrics.precision_recall(fr, fg)
            fid = metrics.fid(fr, fg)
        print(f"modality {m}: FID {fid:.2f}  P {precision:.2f}  R {recall:.2f}")


def completion(args):
    real, gen = np.load(args.real), np.load(args.gen)
    for m in [m for m, o in enumerate(args.observed) if not o]:
        if real.dtype == np.uint8:
            a, b = (torch.from_numpy(x[:, m]).float() / 127.5 - 1 for x in (real, gen))
            ssim, psnr = metrics.image_ssim_psnr(a, b)
        else:
            ssim, psnr = np.mean([metrics.volume_ssim_psnr(a, b) for a, b in zip(real[:, m], gen[:, m])], axis=0)
        print(f"modality {m}: SSIM {ssim:.2f}  PSNR {psnr:.2f}")


def matching_coherence(args):
    def load(path):
        x = torch.from_numpy(np.load(path))
        if x.dtype == torch.uint8:
            return x.float() / 127.5 - 1
        return x[:, :, None] if args.kind == "3d" else x

    train, real, gen = load(args.train), load(args.real), load(args.gen)
    pairs = None
    if args.observed:
        obs = [m for m, o in enumerate(args.observed) if o]
        pairs = [(i, j) for i in obs for j in range(len(args.observed)) if j not in obs]
    scores = []
    for seed in range(3):
        net = mcoh.train_matcher(train, args.kind, seed=seed)
        scores.append(mcoh.mcoh(mcoh.embed(net, gen), mcoh.embed(net, real), args.batch, pairs))
    print(f"MCoh {np.mean(scores):.2f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["generation", "completion", "mcoh"])
    p.add_argument("--real", required=True, help="real test samples")
    p.add_argument("--gen", required=True, help="generated or completed samples")
    p.add_argument("--observed", type=int, nargs="+", help="completion: one 0/1 flag per modality")
    p.add_argument("--radimagenet", help="RadImageNet ResNet-50 weights (MRI precision and recall)")
    p.add_argument("--inception", help="local copy of the FID Inception weights")
    p.add_argument("--train", help="mcoh: real training samples for the matching encoders")
    p.add_argument("--kind", default="3d", choices=["3d", "2d", "latent"],
                   help="mcoh: volumes, images, or 2D latents (N, M, C, H, W)")
    p.add_argument("--batch", type=int, default=128, help="mcoh: samples per batch")
    args = p.parse_args()
    {"generation": generation, "completion": completion, "mcoh": matching_coherence}[args.task](args)


if __name__ == "__main__":
    main()
