"""PA-SF Centered W32 with fused, relative-position-aware FlashAttention."""

import torch
from torch.nn import functional as F

from network_replacestl_wavelet import CenteredWaveletSwinIR
from network_swinir import SwinTransformerBlock, WindowAttention, window_partition


class ChunkedWindowAttention(WindowAttention):
    """Evaluate independent windows in groups to avoid one large attention tensor."""

    @classmethod
    def from_attention(cls, original):
        with torch.random.fork_rng(devices=[]):
            layer = cls(original.dim, original.window_size, original.num_heads,
                        qkv_bias=original.qkv.bias is not None, qk_scale=original.scale,
                        attn_drop=original.attn_drop.p, proj_drop=original.proj_drop.p)
        layer.load_state_dict(original.state_dict())
        return layer

    def forward(self, x, mask=None):
        chunk_size = 4
        compact = mask is not None and mask.ndim == 2
        if compact and (self.training or x.shape[0] <= chunk_size):
            mask = self._dense_mask(mask)
        if self.training or x.shape[0] <= chunk_size:
            return super().forward(x, mask)
        outputs = []
        for start in range(0, x.shape[0], chunk_size):
            stop = min(start + chunk_size, x.shape[0])
            chunk_mask = None
            if mask is not None:
                ids = torch.arange(start, stop, device=mask.device) % mask.shape[0]
                chunk_mask = mask.index_select(0, ids)
                if compact:
                    chunk_mask = self._dense_mask(chunk_mask)
            outputs.append(super().forward(x[start:stop], chunk_mask))
        return torch.cat(outputs, dim=0)

    @staticmethod
    def _dense_mask(regions):
        return torch.where(regions[:, :, None] == regions[:, None, :], 0.0, -100.0)


_compiled_flex_attention = None


def _flex_attention():
    """Compile lazily so CPU tools and other model variants do not require Triton."""
    global _compiled_flex_attention
    if _compiled_flex_attention is None:
        from torch.nn.attention.flex_attention import flex_attention

        _compiled_flex_attention = torch.compile(flex_attention, fullgraph=True, dynamic=False)
    return _compiled_flex_attention


class FlashWindowAttention(ChunkedWindowAttention):
    """Fused attention with Swin's original learned bias and finite shift mask."""

    use_flash = True

    def forward(self, x, mask=None):
        if not x.is_cuda or not self.use_flash or (self.training and self.attn_drop.p):
            return super().forward(x, mask)

        windows, tokens, channels = x.shape
        head_dim = channels // self.num_heads
        q, k, v = self.qkv(x).reshape(windows, tokens, 3, self.num_heads, head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        # FlexAttention requires a power-of-two head dimension. Zero padding
        # preserves dot products; use the original scale and remove padded V.
        padded_dim = 1 << (head_dim - 1).bit_length()
        if padded_dim != head_dim:
            q, k, v = (F.pad(t, (0, padded_dim - head_dim)) for t in (q, k, v))

        height, width = self.window_size
        table = self.relative_position_bias_table

        def relative_bias(head, query, key):
            index = ((query // width - key // width + height - 1) * (2 * width - 1)
                     + query % width - key % width + width - 1)
            return table[index, head]

        if mask is None:
            def score_mod(score, batch, head, query, key):
                return score + relative_bias(head, query, key)
        elif mask.ndim == 2:
            def score_mod(score, batch, head, query, key):
                window = batch % mask.shape[0]
                shift_bias = torch.where(mask[window, query] == mask[window, key], 0.0, -100.0)
                return score + relative_bias(head, query, key) + shift_bias
        else:
            def score_mod(score, batch, head, query, key):
                return score + relative_bias(head, query, key) + mask[batch % mask.shape[0], query, key]

        # The score modifier is evaluated inside the fused kernel rather than
        # materializing the per-head (tokens x tokens) attention matrix.
        attended = _flex_attention()(q, k, v, score_mod=score_mod, scale=self.scale)
        attended = attended[..., :head_dim].transpose(1, 2).reshape(windows, tokens, channels)
        return self.proj_drop(self.proj(attended))


class CompactMaskSwinTransformerBlock(SwinTransformerBlock):
    """Represent dynamic shifted masks as one region ID per token, not a square matrix."""

    @classmethod
    def from_block(cls, original):
        with torch.random.fork_rng(devices=[]):
            layer = cls(original.dim, original.input_resolution, original.num_heads,
                        window_size=original.window_size, shift_size=original.shift_size,
                        mlp_ratio=original.mlp_ratio, qkv_bias=original.attn.qkv.bias is not None,
                        qk_scale=original.attn.scale, drop=original.mlp.drop.p,
                        attn_drop=original.attn.attn_drop.p,
                        drop_path=getattr(original.drop_path, "drop_prob", 0.0),
                        act_layer=type(original.mlp.act), norm_layer=type(original.norm1))
        # Keep the fixed-resolution buffer and checkpoint format unchanged.
        layer.attn_mask = original.attn_mask
        layer.load_state_dict(original.state_dict())
        layer.attn = FlashWindowAttention.from_attention(original.attn)
        return layer

    def calculate_mask(self, x_size):
        height, width = x_size
        regions = torch.zeros((1, height, width, 1), dtype=torch.int32)
        if self.shift_size:
            slices = (slice(0, -self.window_size), slice(-self.window_size, -self.shift_size),
                      slice(-self.shift_size, None))
            for row, h in enumerate(slices):
                for col, w in enumerate(slices):
                    regions[:, h, w, :] = row * 3 + col
        return window_partition(regions, self.window_size).reshape(-1, self.window_size**2)


class Window32CenteredWaveletSwinIR(CenteredWaveletSwinIR):
    def __init__(self, **kwargs):
        if kwargs.get("window_size") != 32:
            raise ValueError("Window32CenteredWaveletSwinIR requires window_size=32.")
        super().__init__(**kwargs)
        for layer in self.layers:
            layer.attention = CompactMaskSwinTransformerBlock.from_block(layer.attention)
