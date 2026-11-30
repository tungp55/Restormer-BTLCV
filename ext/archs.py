"""Restormer variants for the ablations E13 / E14 (P3), built WITHOUT editing or copying Restormer/.

Method: construct the normal `Restormer` (super().__init__), then replace one sub-module inside every TransformerBlock.
Everything else (U-Net, downsampling, layer norm, skip connections, forward) is inherited from `Restormer` unchanged.
Side benefit: the normal network is built first, so with the same seed all the parameters that are kept get EXACTLY
the same initial values as in the baseline E11 (only the replaced module differs).

TransformerBlock (restormer_arch.py) has the attributes  .norm1 .attn (MDTA)  .norm2 .ffn (GDFN).
"""
import torch.nn as nn
from basicsr.models.archs.restormer_arch import Attention, Restormer, TransformerBlock

from .blocks import PlainFFN


class RestormerPlainFFN(Restormer):
    """E13: every GDFN replaced by PlainFFN (same expansion factor, no gate, no depthwise conv)."""

    def __init__(self, ffn_expansion_factor=2.66, bias=False, **kwargs):
        super().__init__(ffn_expansion_factor=ffn_expansion_factor, bias=bias, **kwargs)
        for blk in [m for m in self.modules() if isinstance(m, TransformerBlock)]:
            dim = blk.norm2.body.weight.numel()  # channel count of this block
            blk.ffn = PlainFFN(dim, ffn_expansion_factor, bias)


class RestormerNoDWAttn(Restormer):
    """E14: every MDTA loses the depthwise 3x3 conv on Q, K, V.

    Original MDTA:  qkv = DWConv3x3(Conv1x1(x)) -> split into q, k, v -> transposed (channel) attention
                    softmax(normalize(q) @ normalize(k)^T * temperature) @ v -> Conv1x1.
    Here:           qkv = Conv1x1(x)            -> the same channel attention, the same output projection.
    Only `Attention.qkv_dwconv` is replaced by nn.Identity (the inherited forward calls it, so it just passes x through).
    Kept: transposed channel attention (C x C map, global over pixels), learnable temperature, heads.
    Lost: the local 3x3 spatial context in q/k/v (they become per-pixel functions of the input).
    Parameters removed: 27*dim per block (+ 3*dim bias if bias=True; Restormer's default bias=False).
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for m in [m for m in self.modules() if isinstance(m, Attention)]:
            m.qkv_dwconv = nn.Identity()
