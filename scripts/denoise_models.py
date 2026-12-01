"""Gaussian COLOUR denoisers (P5) built from their own repos WITHOUT modifying them.

    from denoise_models import build_denoiser
    net, info = build_denoiser('restormer_blind')            # one model for all noise levels (official blind checkpoint)
    net, info = build_denoiser('restormer_sigma', sigma=25)   # model trained for sigma=25 only (non-blind checkpoint)
    net, info = build_denoiser('drunet', sigma=25)            # DRUNet (Zhang et al., DPIR repo), sigma = noise level it is told
    y = net(x)   # x: Nx3xHxW float in [0,1], noisy; y: restored, same shape (padding / splitting is done inside `net`)

`info` = dict(name, weights, factor, params_M). Checkpoints are loaded with torch.load(weights_only=True) and
load_state_dict(strict=True); everything is returned on the CPU in eval mode.

Restormer (Restormer/Denoising/test_gaussian_color_denoising.py): config = Options/GaussianColorDenoising_Restormer.yml
(identical `network_g` in the Sigma{15,25,50}.yml files, BiasFree LayerNorm); checkpoint
Denoising/pretrained_models/gaussian_color_denoising_{blind,sigma15,sigma25,sigma50}.pth; the official script pads with
'reflect' to a multiple of 8 and runs the WHOLE image through the network (`RestormerPadded` does the same).

DRUNet (baselines/DPIR/main_dpir_denoising.py, model `drunet_color.pth` from the KAIR GitHub release v1.0): the input is
the noisy image + one extra channel filled with sigma/255 (the *noise level map*; Restormer needs no such input).
Official inference (`mode='onesplit'`): utils_model.test_onesplit(model, L, refield=64), i.e. the image is cut into 4
overlapping quadrants (each a multiple of 64 px) and each quadrant goes through the network once. `mode='full'`: one
forward over the whole image after replicate-padding to a multiple of 8 (the network has 3 stride-2 stages).
DPIR's `models` / `utils` packages are imported under their own names and removed from sys.modules afterwards (the names
are generic; Restormer/Denoising has its own utils.py).
"""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

sys.dont_write_bytecode = True  # do not leave __pycache__ inside the third-party repos

BTL = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DENOISING = os.path.join(BTL, 'Restormer', 'Denoising')
DPIR = os.path.join(BTL, 'baselines', 'DPIR')
DRUNET_WEIGHTS = os.path.join(DPIR, 'model_zoo', 'drunet_color.pth')


class RestormerPadded(nn.Module):
    """Restormer + the official test-time padding: reflect-pad H, W up to a multiple of 8, crop the output back."""

    def __init__(self, net, factor=8):
        super().__init__()
        self.net, self.factor = net, factor

    def forward(self, x):
        h, w = x.shape[2:]
        x = F.pad(x, (0, (-w) % self.factor, 0, (-h) % self.factor), 'reflect')
        return self.net(x)[:, :, :h, :w]


class DRUNetColor(nn.Module):
    """DRUNet + noise level map (sigma given in 0..255 units) + the DPIR inference mode ('onesplit' official | 'full')."""

    def __init__(self, unet, sigma, mode, test_onesplit):
        super().__init__()
        self.unet, self.sigma, self.mode, self._onesplit = unet, float(sigma), mode, test_onesplit

    def forward(self, x):
        n, _, h, w = x.shape
        x = torch.cat([x, torch.full((n, 1, h, w), self.sigma / 255., dtype=x.dtype, device=x.device)], dim=1)
        if self.mode == 'onesplit':
            return self._onesplit(self.unet, x, refield=64)
        assert self.mode == 'full', self.mode
        x = F.pad(x, (0, (-w) % 8, 0, (-h) % 8), 'replicate')  # = DPIR utils_model.test_pad(modulo=8)
        return self.unet(x)[:, :, :h, :w]


def _import_dpir():
    """Returns (UNetRes class, test_onesplit, calculate_ssim) from baselines/DPIR, leaving sys.modules / sys.path as they were.
    calculate_ssim = DPIR's own metric (per-channel MATLAB-style 2D SSIM on uint8), used as a cross-check of skimage's."""
    is_dpir = lambda k: k in ('models', 'utils') or k.startswith(('models.', 'utils.'))
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if is_dpir(k)}
    sys.path.insert(0, DPIR)
    try:
        from models.network_unet import UNetRes
        from utils.utils_model import test_onesplit
        from utils.utils_image import calculate_ssim
        return UNetRes, test_onesplit, calculate_ssim
    finally:
        sys.path.remove(DPIR)
        for k in [k for k in sys.modules if is_dpir(k)]:
            del sys.modules[k]
        sys.modules.update(saved)


def build_denoiser(name, sigma=None, weights='auto', drunet_mode='onesplit'):
    """name: 'restormer_blind' | 'restormer_sigma' (needs sigma in {15,25,50}) | 'drunet' (needs sigma, any value)."""
    assert name in ('restormer_blind', 'restormer_sigma', 'drunet'), name
    if name.startswith('restormer'):
        from basicsr.models.archs.restormer_arch import Restormer  # Restormer/ is on sys.path (see docs/01)
        cfg = yaml.safe_load(open(os.path.join(DENOISING, 'Options', 'GaussianColorDenoising_Restormer.yml')))
        cfg['network_g'].pop('type')
        net, key, factor = Restormer(**cfg['network_g']), 'params', 8
        suffix = '_blind.pth' if name == 'restormer_blind' else f'_sigma{int(sigma)}.pth'
        if weights == 'auto':
            weights = os.path.join(DENOISING, 'pretrained_models', 'gaussian_color_denoising' + suffix)
    else:
        UNetRes, test_onesplit, _ = _import_dpir()
        net = UNetRes(in_nc=4, out_nc=3, nc=[64, 128, 256, 512], nb=4, act_mode='R',
                      downsample_mode='strideconv', upsample_mode='convtranspose')  # as in main_dpir_denoising.py
        key, factor = None, 8
        if weights == 'auto':
            weights = DRUNET_WEIGHTS
    if weights:
        state = torch.load(weights, map_location='cpu', weights_only=True)
        state = state[key] if key else state
        net.load_state_dict({(k[7:] if k.startswith('module.') else k): v for k, v in state.items()}, strict=True)
    params_m = sum(p.numel() for p in net.parameters()) / 1e6
    net = RestormerPadded(net.eval()) if name.startswith('restormer') else DRUNetColor(net.eval(), sigma, drunet_mode, test_onesplit)
    for p in net.parameters():
        p.requires_grad_(False)
    return net.eval(), dict(name=name + (f'_s{int(sigma)}' if sigma is not None else ''), weights=weights, factor=factor,
                            params_M=round(params_m, 3))
