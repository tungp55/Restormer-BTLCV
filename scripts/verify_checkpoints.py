# Kiểm tra các checkpoint pretrained (Denoising / Defocus / Deraining): có khoá "params", load strict=True vào Restormer.
# Chạy: conda run --no-capture-output -n restormer python scripts/verify_checkpoints.py
import os, sys, yaml, torch
from basicsr.models.archs.restormer_arch import Restormer

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Restormer')

# (checkpoint path relative to ROOT, yaml relative to ROOT)
ITEMS = [
    ('Deraining/pretrained_models/deraining.pth', 'Deraining/Options/Deraining_Restormer.yml'),
    ('Defocus_Deblurring/pretrained_models/single_image_defocus_deblurring.pth', 'Defocus_Deblurring/Options/DefocusDeblur_Single_8bit_Restormer.yml'),
    ('Defocus_Deblurring/pretrained_models/dual_pixel_defocus_deblurring.pth', 'Defocus_Deblurring/Options/DefocusDeblur_DualPixel_16bit_Restormer.yml'),
    ('Denoising/pretrained_models/real_denoising.pth', 'Denoising/Options/RealDenoising_Restormer.yml'),
]
for t, T in (('color', 'Color'), ('gray', 'Gray')):
    for v, suffix in (('blind', ''), ('sigma15', 'Sigma15'), ('sigma25', 'Sigma25'), ('sigma50', 'Sigma50')):
        ITEMS.append((f'Denoising/pretrained_models/gaussian_{t}_denoising_{v}.pth',
                      f'Denoising/Options/Gaussian{T}Denoising_Restormer{suffix}.yml'))

ok_all = True
for ck, yml in ITEMS:
    path = os.path.join(ROOT, ck)
    try:
        size = os.path.getsize(path)
        x = yaml.safe_load(open(os.path.join(ROOT, yml)))
        net = x['network_g']; net.pop('type')
        # same call as the test scripts (cpu here)
        ckpt = torch.load(path, map_location='cpu')
        keys = list(ckpt.keys()) if isinstance(ckpt, dict) else type(ckpt)
        has_params = isinstance(ckpt, dict) and 'params' in ckpt
        model = Restormer(**net)
        res = model.load_state_dict(ckpt['params'], strict=True)
        n = sum(p.numel() for p in model.parameters())
        print(f'OK   {ck} | size={size} | keys={keys} | params_key={has_params} | '
              f'inp={net["inp_channels"]} out={net["out_channels"]} LN={net["LayerNorm_type"]} dual={net["dual_pixel_task"]} | '
              f'params={n/1e6:.2f}M | {res}')
    except Exception as e:
        ok_all = False
        print(f'FAIL {ck} | {type(e).__name__}: {e}')
print('ALL OK' if ok_all else 'SOME FAILED')
