import copy
import json
import math
from contextlib import contextmanager
from pathlib import Path

import pytorch_lightning as pl
import torch
from monai.networks.schedulers.rectified_flow import RFlowScheduler
from torch.optim.lr_scheduler import LambdaLR

from .network import build_net

VARIANTS = ("anysyn", "complete-only", "scratch")


class AnySyn(pl.LightningModule):
    """Frozen pretrained backbone with trainable modality attention layers.

    pretrain_backbone=True instead trains the 2D backbone on single-modality samples,
    with the attention layers switched off.
    """

    def __init__(self, backbone, labels, pretrained=None, variant="anysyn", pretrain_backbone=False,
                 lr=4e-4, warmup=1000, steps=20000, lr_floor=0.01, ema_decay=0.9999):
        super().__init__()
        self.save_hyperparameters()
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}")
        if variant != "anysyn":
            # Raised only when --variant complete-only or --variant scratch is given. The default is anysyn.
            raise NotImplementedError("this release implements the main AnySyn variant only")

        self.net, scale = build_net(backbone, labels, pretrained)
        self.register_buffer("scale", torch.tensor(scale))
        self.net.attend = not pretrain_backbone
        self.net.backbone.requires_grad_(pretrain_backbone)
        self.net.attention.requires_grad_(not pretrain_backbone)
        self.ema = copy.deepcopy(self.trained).requires_grad_(False)

        # RFlowScheduler does not call nn.Module.__init__, so it must stay out of the module registry.
        object.__setattr__(self, "flow", RFlowScheduler(
            num_train_timesteps=1000, use_discrete_timesteps=False, sample_method="uniform",
            use_timestep_transform=backbone == "maisi", scale=1.4))

    @classmethod
    def from_release(cls, weights, pretrained):
        """Builds a model from released weights: a folder with config.json and attention.safetensors
        (the EMA weights of the modality attention layers), plus the backbone weights in pretrained."""
        from safetensors.torch import load_file

        weights = Path(weights)
        cfg = json.loads((weights / "config.json").read_text())
        model = cls(cfg["backbone"], cfg["labels"], pretrained)
        state = load_file(str(weights / "attention.safetensors"))
        model.net.attention.load_state_dict(state)
        model.ema.load_state_dict(state)
        return model

    @property
    def trained(self):
        return self.net.backbone if self.hparams.pretrain_backbone else self.net.attention

    def loss(self, batch):
        z, observed = batch["z"] * self.scale, batch["observed"]
        m = observed.shape[1]
        x0 = z.flatten(0, 1)
        if self.hparams.pretrain_backbone:
            t = self.flow.sample_timesteps(x0)
        else:
            t = self.flow.sample_timesteps(z[:, 0]).repeat_interleave(m)  # one time per sample
        eps = torch.randn_like(x0)
        obs = observed.reshape(-1, *[1] * (x0.dim() - 1))

        # The scheduler runs time from data to noise: x_t = (1 - t/T) x0 + (t/T) eps.
        x_t = torch.where(obs, self.flow.add_noise(original_samples=x0, noise=eps, timesteps=t), eps)
        v = self.net(x_t, t, observed, batch.get("spacing"))
        w = obs.expand_as(v).float()
        return ((v.float() - (x0 - eps).float()).abs() * w).sum() / w.sum()

    def training_step(self, batch, batch_idx):
        loss = self.loss(batch)
        self.log("train/loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        with self.ema_weights():
            loss = self.loss(batch)
        self.log("val/loss", loss, prog_bar=True, sync_dist=True)

    def on_train_batch_end(self, *args, **kwargs):
        d = min(self.hparams.ema_decay, (1 + self.global_step) / (10 + self.global_step))
        with torch.no_grad():
            for e, p in zip(self.ema.parameters(), self.trained.parameters()):
                e.mul_(d).add_(p, alpha=1 - d)

    @contextmanager
    def ema_weights(self):
        live = [p.detach().clone() for p in self.trained.parameters()]
        with torch.no_grad():
            for p, e in zip(self.trained.parameters(), self.ema.parameters()):
                p.copy_(e)
        try:
            yield
        finally:
            with torch.no_grad():
                for p, q in zip(self.trained.parameters(), live):
                    p.copy_(q)

    def configure_optimizers(self):
        hp = self.hparams
        opt = torch.optim.AdamW(self.trained.parameters(), lr=hp.lr, weight_decay=0.0)

        def schedule(step):
            if step < hp.warmup:
                return step / max(1, hp.warmup)
            progress = min(1.0, (step - hp.warmup) / max(1, hp.steps - hp.warmup))
            return hp.lr_floor + (1 - hp.lr_floor) * 0.5 * (1 + math.cos(math.pi * progress))

        return {"optimizer": opt, "lr_scheduler": {"scheduler": LambdaLR(opt, schedule), "interval": "step"}}
