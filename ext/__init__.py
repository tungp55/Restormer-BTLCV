"""BTL extensions for Restormer (P3): new losses and blocks, plugged into basicsr WITHOUT editing Restormer/.

    import ext; ext.register()      # makes the new types known to basicsr's YAML-driven factories
    net = ext.build_network({'type': 'RestormerPlainFFN', 'dim': 24, ...})   # for eval / FLOPs scripts

basicsr builds everything from YAML by name:
  network_g.type  -> basicsr.models.archs.define_network   searches the modules listed in `archs._arch_modules`
  pixel_opt.type  -> getattr(basicsr.models.losses, type)  (image_restoration_model.py)
so `register()` only (1) appends our arch module to that list and (2) sets our loss classes as attributes of the
losses module. Files: blocks.py (PlainFFN, AttentionNoDW), archs.py (RestormerPlainFFN, RestormerNoDWAttn), losses.py (L1FFTLoss).
"""
from copy import deepcopy


def register():
    """Idempotent. Call before basicsr creates the model (scripts/train_ext.py does it)."""
    import basicsr.models.losses as losses
    from basicsr.models import archs as basicsr_archs

    from . import archs as ext_archs
    from . import losses as ext_losses

    if ext_archs not in basicsr_archs._arch_modules:
        basicsr_archs._arch_modules.append(ext_archs)  # define_network() getattr()s each module for the class name
    for name in ('L1FFTLoss',):
        setattr(losses, name, getattr(ext_losses, name))


def build_network(opt):
    """Build the generator from a `network_g` dict (with key `type`), like basicsr does. Returns an nn.Module on CPU."""
    register()
    from basicsr.models.archs import define_network
    return define_network(deepcopy(opt))
