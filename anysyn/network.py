from functools import partial

import torch
import torch.nn as nn
from monai.apps.generation.maisi.networks.diffusion_model_unet_maisi import DiffusionModelUNetMaisi
from monai.networks.nets.diffusion_model_unet import DiffusionModelUNet

from .attention import ModalityAttention

# U-Net of the released MAISI-v2 rectified-flow model for brain MRI.
MAISI = dict(
    spatial_dims=3, in_channels=4, out_channels=4,
    num_channels=[64, 128, 256, 512], attention_levels=[False, False, True, True],
    num_head_channels=[0, 0, 32, 32], num_res_blocks=2, resblock_updown=True,
    include_top_region_index_input=False, include_bottom_region_index_input=False,
    include_spacing_input=True, num_class_embeds=128, include_fc=True,
)

# 2D U-Nets: 32x32 images, 64x64 images, and 4x24x32 latents.
UNET2D = {
    "unet32": dict(in_channels=3, channels=(64, 128, 256),
                   attention_levels=(False, True, True), num_head_channels=(0, 32, 32)),
    "unet64": dict(in_channels=3, channels=(64, 128, 256, 256),
                   attention_levels=(False, False, True, True), num_head_channels=(0, 0, 32, 32)),
    "unet-latent": dict(in_channels=4, channels=(128, 256, 512),
                        attention_levels=(False, True, True), num_head_channels=(0, 32, 32)),
}


class AnySynNet(nn.Module):
    """One unimodal generator shared by all modalities, with a modality attention layer
    after every down, middle, and up block. The backbone itself is left unchanged."""

    def __init__(self, backbone, labels):
        super().__init__()
        self.backbone = backbone
        self.n_mod = len(labels)
        self.register_buffer("labels", torch.as_tensor(labels, dtype=torch.long), persistent=False)

        ch = list(backbone.block_out_channels)
        blocks = [*backbone.down_blocks, backbone.middle_block, *backbone.up_blocks]
        self.attention = nn.ModuleList(ModalityAttention(c, self.n_mod) for c in ch + ch[-1:] + ch[::-1])
        for block, layer in zip(blocks, self.attention):
            block.register_forward_hook(partial(self._attend, layer))
        self.attend = True
        self.observed = None

    def _attend(self, layer, block, args, out):
        if not self.attend:
            return None
        if isinstance(out, tuple):  # down blocks also return their skip features
            return layer(out[0], self.observed), out[1]
        return layer(out, self.observed)

    def forward(self, x, t, observed=None, spacing=None):
        """x: (B * M, C, *spatial), t: (B * M,), observed: (B, M) bool, spacing: (B, 3)."""
        self.observed = observed
        labels = self.labels.repeat(x.shape[0] // self.n_mod)
        cond = {} if spacing is None else {"spacing_tensor": spacing.repeat_interleave(self.n_mod, dim=0)}
        return self.backbone(x=x, timesteps=t, class_labels=labels, **cond)


def build_net(backbone, labels, pretrained=None):
    """Returns the network and the scale of its input representations."""
    scale = 1.0
    if backbone == "maisi":
        unet = DiffusionModelUNetMaisi(**MAISI, use_flash_attention=torch.cuda.is_available())
        if pretrained is not None:
            ckpt = torch.load(pretrained, map_location="cpu", weights_only=False)
            unet.load_state_dict(ckpt["unet_state_dict"])
            scale = float(ckpt["scale_factor"])
        return AnySynNet(unet, labels), scale

    arch = UNET2D[backbone]
    unet = DiffusionModelUNet(
        spatial_dims=2, out_channels=arch["in_channels"], num_res_blocks=2, norm_num_groups=32,
        resblock_updown=True, num_class_embeds=len(labels), **arch,
    )
    if pretrained is not None:
        unet.load_state_dict(torch.load(pretrained, map_location="cpu"))
    return AnySynNet(unet, labels), scale
