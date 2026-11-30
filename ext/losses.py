"""Frequency-domain loss for E12 (P3).

Reference followed: the "frequency reconstruction loss" of MIMO-UNet
  S.-J. Cho, S.-W. Ji, J.-P. Hong, S.-W. Jung, S.-J. Ko, "Rethinking Coarse-to-Fine Approach in Single Image Deblurring",
  ICCV 2021 (L1 distance between the 2-D FFTs of prediction and target, real and imaginary parts, weight lambda = 0.1),
reused as  L = L1 + 0.1 * L_fft  by DeepRFT (Mao et al., AAAI 2023). Neither MPRNet nor NAFNet use an FFT loss
(checked in the cloned repos: no "fft" in their code); MPRNet's extra term is an edge loss.
Differences from MIMO-UNet: single scale (Restormer has one output), `torch.fft.rfft2` (one-sided spectrum, the
conjugate-symmetric half is not counted twice) instead of the old two-sided `torch.rfft(..., onesided=False)`.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from basicsr.utils import get_root_logger


def fft_l1(pred, target, norm='backward'):
    """Mean |Re| and |Im| difference of the 2-D real FFT over the last two dims. pred, target: N x C x H x W.

    norm='backward' (torch default, = MIMO-UNet / DeepRFT): the FFT is NOT scaled, a bin has size ~ sqrt(H*W) x the
    pixel error, so the FFT term is much larger than the L1 term for the same lambda (see the ratio logged by L1FFTLoss).
    norm='ortho': unitary FFT (Parseval), same scale as the pixel error.
    """
    fp = torch.fft.rfft2(pred.float(), norm=norm)  # complex, N x C x H x (W//2+1); cast to fp32 (fft needs it under autocast)
    ft = torch.fft.rfft2(target.float(), norm=norm)
    return F.l1_loss(torch.view_as_real(fp), torch.view_as_real(ft))  # view_as_real: ... x 2 = (real, imag)


class L1FFTLoss(nn.Module):
    """L = loss_weight * ( L1(pred, target) + fft_weight * fft_l1(pred, target) ).

    Used from a YAML as   pixel_opt: {type: L1FFTLoss, loss_weight: 1, fft_weight: 0.1}
    (basicsr's ImageCleanModel builds `getattr(basicsr.models.losses, type)(**pixel_opt)` and calls it as loss(pred, gt)).
    Every `log_every` calls the two terms are written to the training log (one .item() = one GPU sync per 100 iterations).
    """

    def __init__(self, loss_weight=1.0, fft_weight=0.1, norm='backward', log_every=100):
        super().__init__()
        self.loss_weight, self.fft_weight, self.norm = loss_weight, fft_weight, norm
        self.log_every, self._calls = log_every, 0

    def forward(self, pred, target, **kwargs):
        l1 = F.l1_loss(pred, target)
        lf = fft_l1(pred, target, self.norm)
        self._calls += 1
        if self.log_every and self._calls % self.log_every == 0:
            get_root_logger().info(f'[L1FFTLoss] call {self._calls}: l1={l1.item():.4e}  fft_l1={lf.item():.4e}  '
                                   f'weighted fft/l1 = {self.fft_weight * lf.item() / max(l1.item(), 1e-12):.2f}')
        return self.loss_weight * (l1 + self.fft_weight * lf)
