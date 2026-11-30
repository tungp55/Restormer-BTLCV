"""Build the deblurring networks (Restormer, MPRNet, NAFNet) from their own repos WITHOUT modifying them.

    from baseline_models import build_model
    model, factor, weights = build_model('nafnet', weights=None)      # random init (e.g. for FLOPs)
    model, factor, weights = build_model('mprnet', weights='auto')    # official GoPro checkpoint, strict load

Repos: Restormer in BTL/Restormer/, the baselines in BTL/baselines/<name>/ (URL + commit: baselines/README.md).
`factor` = H and W must be multiples of this (pad before calling the model).
Checkpoints are loaded with torch.load(weights_only=True) and load_state_dict(strict=True).

Why a custom loader for NAFNet: NAFNet and Restormer both ship a top-level package called `basicsr`
(different code), so a plain `import` would pick up the wrong one. NAFNet's architecture files are loaded under a
temporary FAKE `basicsr` package, and the real entries of sys.modules are restored afterwards.
"""
import importlib
import importlib.util
import os
import sys
import types

import torch
import yaml

sys.dont_write_bytecode = True  # do not leave __pycache__ inside the (read-only by convention) baseline repos

BTL = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
BASELINES = os.path.join(BTL, 'baselines')

MODELS = ('restormer', 'mprnet', 'nafnet')
FACTOR = {'restormer': 8, 'mprnet': 8, 'nafnet': 16}  # NAFNet: 4 downsamplings -> 16
DEFAULT_WEIGHTS = {
    'restormer': os.path.join(BTL, 'Restormer/Motion_Deblurring/pretrained_models/motion_deblurring.pth'),
    'mprnet': os.path.join(BASELINES, 'MPRNet/Deblurring/pretrained_models/model_deblurring.pth'),
    'nafnet': os.path.join(BASELINES, 'NAFNet/experiments/pretrained_models/NAFNet-GoPro-width64.pth'),
}
# network settings = NAFNet/options/test/GoPro/NAFNet-width64.yml (network_g)
NAFNET_WIDTH64 = dict(width=64, enc_blk_nums=[1, 1, 1, 28], middle_blk_num=1, dec_blk_nums=[1, 1, 1, 1])


def _load_nafnet_arch():
    """Import NAFNet/basicsr/models/archs/NAFNet_arch.py under a fake `basicsr` package; returns the module."""
    archs = os.path.join(BASELINES, 'NAFNet', 'basicsr', 'models', 'archs')
    is_basicsr = lambda k: k == 'basicsr' or k.startswith('basicsr.')
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if is_basicsr(k)}
    try:
        for name in ('basicsr', 'basicsr.models', 'basicsr.models.archs'):  # empty packages, their __init__ is NOT run
            pkg = types.ModuleType(name)
            pkg.__path__ = [archs]  # submodules (arch_util, local_arch, NAFNet_arch) are found here
            sys.modules[name] = pkg
        utils = types.ModuleType('basicsr.utils')
        utils.get_root_logger = None  # imported by arch_util.py, never used for inference
        sys.modules['basicsr.utils'] = utils
        return importlib.import_module('basicsr.models.archs.NAFNet_arch')
    finally:
        for k in [k for k in sys.modules if is_basicsr(k)]:
            del sys.modules[k]
        sys.modules.update(saved)


def _load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_model(name, weights=None, tlc=False):
    """Returns (model in eval mode on CPU, size factor, weights path or None).

    weights : None = random init; 'auto' = DEFAULT_WEIGHTS[name]; else a path.
    tlc     : NAFNet only. True = NAFNetLocal, i.e. TLC (Chu et al., ECCV 2022): the global average pooling of
              every Simplified Channel Attention becomes a local pooling window sized for 256x256 training patches
              (this is what NAFNet's official GoPro test config uses). False = plain NAFNet (global pooling).
    """
    assert name in MODELS, name
    assert not tlc or name == 'nafnet', 'tlc is only defined for nafnet'
    if weights == 'auto':
        weights = DEFAULT_WEIGHTS[name]

    if name == 'restormer':
        from basicsr.models.archs.restormer_arch import Restormer  # Restormer/ is on sys.path (see docs/01)
        cfg = yaml.safe_load(open(os.path.join(BTL, 'Restormer/Motion_Deblurring/Options/Deblurring_Restormer.yml')))
        cfg['network_g'].pop('type')
        model, key = Restormer(**cfg['network_g']), 'params'
    elif name == 'mprnet':
        model = _load_file('mprnet_arch', os.path.join(BASELINES, 'MPRNet/Deblurring/MPRNet.py')).MPRNet()
        key = 'state_dict'
    else:
        arch = _load_nafnet_arch()
        model = (arch.NAFNetLocal if tlc else arch.NAFNet)(**NAFNET_WIDTH64)
        key = 'params'

    if weights:
        state = torch.load(weights, map_location='cpu', weights_only=True)[key]
        state = {(k[7:] if k.startswith('module.') else k): v for k, v in state.items()}  # DataParallel prefix
        model.load_state_dict(state, strict=True)
    return model.eval(), FACTOR[name], weights
