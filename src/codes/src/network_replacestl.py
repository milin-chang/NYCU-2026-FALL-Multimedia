"""SwinIR-S with ESC-inspired partial convolutional attention and optional SAFM gating."""

import torch
from torch import nn
from torch.nn import functional as F

from network_swinir import SwinIR


class FacialPerceptionMap(nn.Module):
    """Predict one shared spatial gain from LR features using four SAFM scales."""

    def __init__(self, dim):
        super().__init__()
        levels = 4
        if dim % levels:
            raise ValueError("Feature channels must be divisible by four.")
        channels = dim // levels
        self.filters = nn.ModuleList([
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
            for _ in range(levels)
        ])
        self.aggregate = nn.Conv2d(dim, 1, 1)
        nn.init.normal_(self.aggregate.weight, std=0.01)
        nn.init.zeros_(self.aggregate.bias)

    def forward(self, features):
        height, width = features.shape[-2:]
        outputs = []
        for level, (chunk, spatial_filter) in enumerate(zip(features.chunk(4, dim=1), self.filters)):
            if level:
                size = (max(1, height // 2**level), max(1, width // 2**level))
                chunk = F.adaptive_max_pool2d(chunk, size)
            filtered = spatial_filter(chunk)
            if level:
                filtered = F.interpolate(filtered, size=(height, width), mode="nearest")
            outputs.append(filtered)
        return 2 * torch.sigmoid(self.aggregate(F.gelu(torch.cat(outputs, dim=1))))


class ConvAttnBlock(nn.Module):
    """Replace an STL's attention operator while retaining its FFN and residuals."""

    def __init__(self, stl, partial_channels, kernel_size):
        super().__init__()
        self.dim = stl.dim
        self.input_resolution = stl.input_resolution
        self.partial_channels = partial_channels
        self.kernel_size = kernel_size
        self.norm1 = stl.norm1
        self.norm2 = stl.norm2
        self.mlp = stl.mlp
        self.drop_path = stl.drop_path
        self.dynamic_kernel = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(partial_channels, partial_channels // 2, 1),
            nn.GELU(),
            nn.Conv2d(partial_channels // 2, partial_channels * 9, 1),
        )
        nn.init.zeros_(self.dynamic_kernel[-1].weight)
        nn.init.zeros_(self.dynamic_kernel[-1].bias)
        self.mix = nn.Conv2d(self.dim, self.dim, 1)

    def forward(self, tokens, size, shared_kernel, perception_map=None):
        batch, _, channels = tokens.shape
        height, width = size
        features = self.norm1(tokens).transpose(1, 2).reshape(batch, channels, height, width)
        partial, bypass = features.split([self.partial_channels, channels - self.partial_channels], dim=1)
        dynamic = self.dynamic_kernel(partial).reshape(batch * self.partial_channels, 1, 3, 3)
        dynamic_output = F.conv2d(
            partial.reshape(1, batch * self.partial_channels, height, width),
            dynamic, padding=1, groups=batch * self.partial_channels,
        ).reshape(batch, self.partial_channels, height, width)
        static_output = F.conv2d(partial, shared_kernel, padding=self.kernel_size // 2)
        delta = self.mix(torch.cat((static_output + dynamic_output, bypass), dim=1))
        if perception_map is not None:
            delta = delta * perception_map
        tokens = tokens + self.drop_path(delta.flatten(2).transpose(1, 2))
        return tokens + self.drop_path(self.mlp(self.norm2(tokens)))

    def flops(self):
        height, width = self.input_resolution
        pixels = height * width
        partial = self.partial_channels
        hidden = self.mlp.fc1.out_features
        return (pixels * (2 * self.dim + partial**2 * self.kernel_size**2
                          + 9 * partial + self.dim**2 + 2 * self.dim * hidden)
                + partial * (partial // 2) * 10)


class ReplacementRSTB(nn.Module):
    """One original STL followed by five ConvAttn or PA ConvAttn layers."""

    def __init__(self, rstb, partial_channels, kernel_size, shift):
        super().__init__()
        original = rstb.residual_group.blocks
        # Alternate regular and shifted windows across the surviving attention layers.
        attention_index = int(shift)
        self.attention = original[attention_index]
        self.convolutions = nn.ModuleList([
            ConvAttnBlock(block, partial_channels, kernel_size)
            for index, block in enumerate(original) if index != attention_index
        ])
        self.conv = rstb.conv
        self.patch_embed = rstb.patch_embed
        self.patch_unembed = rstb.patch_unembed
        self.dim = rstb.dim
        self.input_resolution = rstb.input_resolution

    def forward(self, tokens, size, shared_kernel, perception_map):
        residual = self.attention(tokens, size)
        for block in self.convolutions:
            residual = block(residual, size, shared_kernel, perception_map)
        residual = self.patch_unembed(residual, size)
        return tokens + self.patch_embed(self.conv(residual))

    def flops(self):
        height, width = self.input_resolution
        return (self.attention.flops() + sum(block.flops() for block in self.convolutions)
                + height * width * self.dim**2 * 9
                + self.patch_embed.flops() + self.patch_unembed.flops())


class ReplacementSwinIR(SwinIR):
    """Four hybrid RSTBs sharing a large kernel and, in PA mode, one SAFM map."""

    def __init__(self, *, perception_aware=False, partial_channels=8, kernel_size=13, **kwargs):
        super().__init__(**kwargs)
        if any(len(layer.residual_group.blocks) != 6 for layer in self.layers):
            raise ValueError("ReplacementSwinIR expects six original STLs per RSTB.")
        if not 2 <= partial_channels < self.embed_dim or kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("Invalid partial channels or large kernel size.")
        self.shared_kernel = nn.Parameter(torch.empty(partial_channels, partial_channels, kernel_size, kernel_size))
        nn.init.orthogonal_(self.shared_kernel)
        self.layers = nn.ModuleList([
            ReplacementRSTB(layer, partial_channels, kernel_size, shift=bool(index % 2))
            for index, layer in enumerate(self.layers)
        ])
        self.perception = FacialPerceptionMap(self.embed_dim) if perception_aware else None

    def forward_features(self, features):
        size = features.shape[-2:]
        perception_map = self.perception(features) if self.perception is not None else None
        tokens = self.patch_embed(features)
        if self.ape:
            tokens = tokens + self.absolute_pos_embed
        tokens = self.pos_drop(tokens)
        for layer in self.layers:
            tokens = layer(tokens, size, self.shared_kernel, perception_map)
        return self.patch_unembed(self.norm(tokens), size)
