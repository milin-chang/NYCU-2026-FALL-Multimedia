"""Second PA variant: prevent the shared SAFM map from becoming a global gain."""

import torch
from torch import nn

from network_replacestl import ReplacementSwinIR


class CenteredPerceptionMap(nn.Module):
    """Normalize spatial contrast and keep the image-wide mean gain at one."""

    def __init__(self, safm):
        super().__init__()
        self.safm = safm

    def forward(self, features):
        # Keep the small spatial differences in FP32 before normalizing them.
        with torch.autocast(features.device.type, enabled=False):
            gain = self.safm(features.float())
            centered = gain - gain.mean(dim=(2, 3), keepdim=True)
            scale = (centered.square().mean(dim=(2, 3), keepdim=True) + 1e-6).sqrt()
            contrast = torch.tanh(centered / scale)
            contrast = contrast - contrast.mean(dim=(2, 3), keepdim=True)
            gain = 1 + 0.25 * contrast
        return gain.to(features.dtype)


class CenteredReplacementSwinIR(ReplacementSwinIR):
    def __init__(self, **kwargs):
        super().__init__(perception_aware=True, **kwargs)
        self.perception = CenteredPerceptionMap(self.perception)
