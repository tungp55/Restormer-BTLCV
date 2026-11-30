"""Replacement block for the ablation E13 (P3). Nothing is copied from Restormer: the block is a new 3-line module
with the same constructor signature as the original `FeedForward` (GDFN), so it can be dropped in (see archs.py).

Restormer's TransformerBlock is   x = x + MDTA(LN(x));  x = x + GDFN(LN(x)),  with
  MDTA = class `Attention`    in basicsr/models/archs/restormer_arch.py
  GDFN = class `FeedForward`  in the same file.
(E14 needs no new class: MDTA's depthwise conv is switched off by replacing it with nn.Identity, see archs.py.)
"""
import torch.nn as nn
import torch.nn.functional as F


class PlainFFN(nn.Module):
    """E13: plain feed-forward network, the ablation of GDFN (Restormer paper, Table 7).

    GDFN : 1x1 conv (dim -> 2h) -> depthwise 3x3 conv (2h) -> split in two halves, GELU(x1) * x2 -> 1x1 conv (h -> dim)
    Plain: 1x1 conv (dim -> h)  -> GELU                                                           -> 1x1 conv (h -> dim)

    Same hidden width h = int(dim * ffn_expansion_factor) as GDFN, so what is removed is exactly
      (1) the gate (the second branch x2 and the element-wise product), and
      (2) the depthwise 3x3 conv (the only spatial mixing inside the FFN: the block becomes purely per-pixel).
    Parameters per block: 2*dim*h (GDFN: 3*dim*h + 18*h), so the FFN shrinks by about a third.
    """

    def __init__(self, dim, ffn_expansion_factor, bias):
        super().__init__()
        hidden = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden, kernel_size=1, bias=bias)
        self.project_out = nn.Conv2d(hidden, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        return self.project_out(F.gelu(self.project_in(x)))
