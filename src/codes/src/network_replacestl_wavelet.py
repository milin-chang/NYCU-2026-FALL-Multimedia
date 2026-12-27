"""PA-SF Centered: shared spatial gain guides wavelet-domain FFN corrections."""

import torch
from torch import nn
from torch.nn import functional as F

from network_replacestl import ConvAttnBlock
from network_replacestl_centered import CenteredReplacementSwinIR


def haar_dwt(x):
    """One orthonormal Haar level, with subbands in LL, LH, HL, HH order."""
    a, b = x[..., 0::2, 0::2], x[..., 0::2, 1::2]
    c, d = x[..., 1::2, 0::2], x[..., 1::2, 1::2]
    top_sum, bottom_sum = a + b, c + d
    top_diff, bottom_diff = a - b, c - d
    return ((top_sum + bottom_sum) * 0.5, (top_sum - bottom_sum) * 0.5,
            (top_diff + bottom_diff) * 0.5, (top_diff - bottom_diff) * 0.5)


def haar_idwt(ll, lh, hl, hh):
    """Invert Haar coefficients using pixel shuffle to interleave 2x2 tiles."""
    s, t = ll + lh, ll - lh
    u, v = hl + hh, hl - hh
    tiles = torch.stack((s + u, s - u, t + v, t - v), dim=2) * 0.5
    return F.pixel_shuffle(tiles.flatten(1, 2), 2)


class WaveletLocalMixMLP(nn.Module):
    """Zero-initialized residual with independent LF and shared HF filters."""

    def __init__(self, mlp):
        super().__init__()
        self.fc1, self.act, self.fc2, self.drop = mlp.fc1, mlp.act, mlp.fc2, mlp.drop
        hidden = self.fc1.out_features
        with torch.random.fork_rng(devices=[]):
            self.low = nn.Conv2d(hidden, hidden, 1, groups=hidden)
            self.high = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        for conv in (self.low, self.high):
            nn.init.zeros_(conv.weight)
            nn.init.zeros_(conv.bias)

    def forward(self, tokens, size, half_gain):
        hidden = self.drop(self.act(self.fc1(tokens)))
        batch, _, channels = hidden.shape
        height, width = size
        spatial = hidden.transpose(1, 2).reshape(batch, channels, height, width)
        ll, lh, hl, hh = haar_dwt(spatial)
        # Stack the three orientations on the batch axis to share one convolution.
        high = self.high(torch.cat((lh, hl, hh), dim=0))
        lh, hl, hh = (band * half_gain for band in high.chunk(3, dim=0))
        delta = haar_idwt(self.low(ll), lh, hl, hh)
        hidden = hidden + delta.flatten(2).transpose(1, 2)
        return self.drop(self.fc2(hidden))


class WaveletConvAttnBlock(ConvAttnBlock):
    """Retain original PA ConvAttn and apply the same gain to HF corrections."""

    def __init__(self, original):
        nn.Module.__init__(self)
        for name in ("dim", "input_resolution", "partial_channels", "kernel_size",
                     "norm1", "norm2", "drop_path", "dynamic_kernel", "mix"):
            setattr(self, name, getattr(original, name))
        self.mlp = WaveletLocalMixMLP(original.mlp)

    def forward(self, tokens, size, shared_kernel, perception_map=None):
        gain, half_gain = perception_map
        batch, _, channels = tokens.shape
        height, width = size
        features = self.norm1(tokens).transpose(1, 2).reshape(batch, channels, height, width)
        partial, bypass = features.split([self.partial_channels, channels - self.partial_channels], dim=1)
        dynamic = self.dynamic_kernel(partial).reshape(batch * self.partial_channels, 1, 3, 3)
        dynamic_output = F.conv2d(partial.reshape(1, batch * self.partial_channels, height, width),
                                  dynamic, padding=1, groups=batch * self.partial_channels)
        dynamic_output = dynamic_output.reshape(batch, self.partial_channels, height, width)
        static_output = F.conv2d(partial, shared_kernel, padding=self.kernel_size // 2)
        delta = self.mix(torch.cat((static_output + dynamic_output, bypass), dim=1)) * gain
        tokens = tokens + self.drop_path(delta.flatten(2).transpose(1, 2))
        return tokens + self.drop_path(self.mlp(self.norm2(tokens), size, half_gain))

    def flops(self):
        height, width = self.input_resolution
        # Convolution MACs only; fixed Haar arithmetic and gating are excluded.
        return super().flops() + (height // 2) * (width // 2) * self.mlp.fc1.out_features * 28


class CenteredWaveletSwinIR(CenteredReplacementSwinIR):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for layer in self.layers:
            layer.convolutions = nn.ModuleList(WaveletConvAttnBlock(block) for block in layer.convolutions)

    def forward_features(self, features):
        size = features.shape[-2:]
        gain = self.perception(features)
        # The original Centered map and its band-aligned counterpart are computed once.
        maps = (gain, F.avg_pool2d(gain, 2, 2))
        tokens = self.patch_embed(features)
        if self.ape:
            tokens = tokens + self.absolute_pos_embed
        tokens = self.pos_drop(tokens)
        for layer in self.layers:
            tokens = layer(tokens, size, self.shared_kernel, maps)
        return self.patch_unembed(self.norm(tokens), size)
