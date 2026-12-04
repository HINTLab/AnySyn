import torch
from monai.apps.generation.maisi.networks.autoencoderkl_maisi import AutoencoderKlMaisi

AUTOENCODER = dict(
    spatial_dims=3, in_channels=1, out_channels=1, latent_channels=4,
    num_channels=[64, 128, 256], num_res_blocks=[2, 2, 2], norm_num_groups=32, norm_eps=1e-6,
    attention_levels=[False, False, False], with_encoder_nonlocal_attn=False,
    with_decoder_nonlocal_attn=False, use_checkpointing=False, use_convtranspose=False,
    norm_float16=False, num_splits=1, dim_split=1,
)


class MaisiCodec:
    """Frozen MAISI autoencoder. Each modality is encoded on its own.

    Volumes are (B, M, D, H, W) in [-1, 1]; latents are (B, M, 4, D/4, H/4, W/4).
    """

    def __init__(self, weights, device="cuda"):
        self.vae = AutoencoderKlMaisi(**AUTOENCODER)
        self.vae.load_state_dict(torch.load(weights, map_location="cpu"))
        self.vae.requires_grad_(False).eval().to(device)
        self.device = device

    @torch.no_grad()
    def encode(self, volumes):
        b, m = volumes.shape[:2]
        z = []
        for x in volumes.flatten(0, 1):
            mu, sigma = self.vae.encode(((x[None, None] + 1) / 2).to(self.device))
            z.append((mu + sigma * torch.randn_like(sigma)).cpu())
        return torch.cat(z).reshape(b, m, *z[0].shape[1:])

    @torch.no_grad()
    def decode(self, latents):
        b, m = latents.shape[:2]
        x = [self.vae.decode(z[None].to(self.device)).cpu() * 2 - 1 for z in latents.flatten(0, 1)]
        return torch.cat(x).reshape(b, m, *x[0].shape[2:])
