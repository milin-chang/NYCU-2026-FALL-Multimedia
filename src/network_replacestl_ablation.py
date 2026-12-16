"""Single-factor PA-SFIR W32 ablations with shared initialization."""

from torch import nn

from network_replacestl import ConvAttnBlock
from network_replacestl_wavelet import WaveletConvAttnBlock
from network_replacestl_wavelet_w32 import Window32CenteredWaveletSwinIR
from network_swinir import Mlp


class UnitSpatialGain(nn.Module):
    def forward(self, features):
        return features.new_ones((features.shape[0], 1, *features.shape[-2:]))


class PlainFFN(Mlp):
    def __init__(self, wavelet_mlp):
        nn.Module.__init__(self)
        self.fc1, self.act = wavelet_mlp.fc1, wavelet_mlp.act
        self.fc2, self.drop = wavelet_mlp.fc2, wavelet_mlp.drop

    def forward(self, tokens, size, half_gain):
        return super().forward(tokens)


class PlainFFNConvAttnBlock(WaveletConvAttnBlock):
    def __init__(self, block):
        super().__init__(block)
        self.mlp = PlainFFN(block.mlp)

    def flops(self):
        return ConvAttnBlock.flops(self)


class AblationW32SwinIR(Window32CenteredWaveletSwinIR):
    def __init__(self, *, ablation, **kwargs):
        super().__init__(**kwargs)
        if ablation == "no-gain":
            self.perception = UnitSpatialGain()
        elif ablation == "no-wavelet":
            for layer in self.layers:
                layer.convolutions = nn.ModuleList(PlainFFNConvAttnBlock(block) for block in layer.convolutions)
        else:
            raise ValueError(f"Unknown PA-SFIR ablation: {ablation}")
