import argparse
import os

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader

from anysyn.data import TupleDataset
from anysyn.model import VARIANTS, AnySyn
from anysyn.network import UNET2D

PRESETS = {
    "maisi": dict(lr=4e-4, warmup=1000, steps=20000, lr_floor=0.01, ema_decay=0.9999),
    "unet32": dict(lr=2e-4, warmup=500, steps=20000, lr_floor=0.05, ema_decay=0.999),
    "unet64": dict(lr=2e-4, warmup=500, steps=20000, lr_floor=0.05, ema_decay=0.999),
    "unet-latent": dict(lr=1e-4, warmup=500, steps=30000, lr_floor=0.05, ema_decay=0.9995),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", required=True, choices=["maisi", *UNET2D])
    p.add_argument("--data", required=True, help="training samples, complete and partially observed")
    p.add_argument("--val", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--pretrained", help="weights of the unimodal generator")
    p.add_argument("--labels", type=int, nargs="+", help="MAISI class label of each modality")
    p.add_argument("--variant", default="anysyn", choices=VARIANTS)
    p.add_argument("--pretrain-backbone", action="store_true",
                   help="train the 2D backbone on single-modality samples")
    p.add_argument("--steps", type=int)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--devices", type=int, default=1)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--val-every", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    pl.seed_everything(args.seed, workers=True)

    train, val = TupleDataset(args.data), TupleDataset(args.val)
    hp = dict(PRESETS[args.backbone])
    hp["steps"] = args.steps or hp["steps"]
    labels = args.labels or list(range(train.observed.shape[1]))
    model = AnySyn(args.backbone, labels, args.pretrained, args.variant, args.pretrain_backbone, **hp)

    trainer = pl.Trainer(
        default_root_dir=args.out, max_steps=hp["steps"], devices=args.devices,
        strategy="ddp" if args.devices > 1 else "auto", precision="bf16-mixed",
        gradient_clip_val=None if args.backbone == "maisi" else 1.0,
        val_check_interval=args.val_every, check_val_every_n_epoch=None,
        callbacks=[ModelCheckpoint(dirpath=args.out, filename="best", monitor="val/loss", save_last=True)],
    )
    trainer.fit(
        model,
        DataLoader(train, args.batch, shuffle=True, drop_last=True, num_workers=args.workers),
        DataLoader(val, args.batch, num_workers=2),
    )
    if args.pretrain_backbone and trainer.is_global_zero:
        with model.ema_weights():
            torch.save(model.net.backbone.state_dict(), os.path.join(args.out, "backbone.pt"))


if __name__ == "__main__":
    main()
