import torch
import torch.nn as nn


class ModalityAttention(nn.Module):
    """Attention across the modality branches at each spatial position.

    Features are (B * M, C, *spatial); consecutive M entries belong to one sample.
    """

    def __init__(self, channels, n_mod, head_channels=32):
        super().__init__()
        self.n_mod = n_mod
        self.norm = nn.LayerNorm(channels)
        self.mod_embed = nn.Parameter(torch.zeros(n_mod, channels))
        self.attn = nn.MultiheadAttention(channels, max(1, channels // head_channels), batch_first=True)
        self.proj_out = nn.Linear(channels, channels)
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)
        self.norm_g = nn.LayerNorm(channels)
        self.proj_g = nn.Linear(channels, channels)
        self.global_embed = nn.Parameter(torch.zeros(channels))

    def forward(self, h, observed=None):
        m, c = self.n_mod, h.shape[1]
        b = h.shape[0] // m
        n = h[0, 0].numel()
        tokens = h.reshape(b, m, c, n).permute(0, 3, 1, 2).reshape(b * n, m, c)
        local = self.norm(tokens) + self.mod_embed
        glob = self.proj_g(self.norm_g(h.reshape(b, m, c, n).mean(-1))) + self.mod_embed + self.global_embed
        glob = glob[:, None].expand(b, n, m, c).reshape(b * n, m, c)
        keys = torch.cat([local, glob], dim=1)

        mask = None
        if observed is not None and not observed.all():
            mask = (~observed)[:, None].expand(b, n, m).reshape(b * n, m).repeat(1, 2)
        out, _ = self.attn(local, keys, keys, key_padding_mask=mask, need_weights=False)

        tokens = tokens + self.proj_out(out)
        return tokens.reshape(b, n, m, c).permute(0, 2, 3, 1).reshape(h.shape)
