"""UNLOGGED probe (not an experiment attempt): is E03's tiled inference biased vs full-frame inference?

Full-frame fp32 does not fit in 8 GB, but full-frame under fp16/bf16 autocast does (~4.3 GiB). For 12 frames
(every 93rd image of the GoPro test set) compare PSNR of: E03 tiled-720 fp32 (read from the E03 per_image.csv)
vs full-frame fp16 and full-frame bf16. Run from Restormer/Motion_Deblurring:
    python ../../scripts/probe_fullframe_amp_vs_tiled.py
Result on 2026-11-29: tiled720 fp32 33.083 dB | full fp16 32.756 | full bf16 32.752 (see docs/07).
"""
import sys, os, csv, numpy as np, torch, yaml, cv2, torch.nn.functional as F
sys.path.insert(0, '/home/tungp/DiHoc/CV/BTL/scripts')
from eval_psnr_ssim import psnr_matlab, read_rgb
from basicsr.models.archs.restormer_arch import Restormer
from skimage import img_as_ubyte
x = yaml.load(open('Options/Deblurring_Restormer.yml'), Loader=yaml.CLoader); x['network_g'].pop('type')
m = Restormer(**x['network_g']); m.load_state_dict(torch.load('pretrained_models/motion_deblurring.pth')['params']); m.cuda().eval()
rows = list(csv.DictReader(open('/home/tungp/DiHoc/CV/BTL/runs/E03_gopro_eval_pretrained/latest/per_image.csv')))
sel = rows[::93][:12]
D = 'Datasets/test/GoPro'
res = {k: [] for k in ['tiled720_fp32(E03)', 'full_fp16', 'full_bf16']}
for r in sel:
    n = r['name']; gt = read_rgb(f'{D}/target/{n}.png'); inp = read_rgb(f'{D}/input/{n}.png')
    res['tiled720_fp32(E03)'].append(float(r['psnr']))
    for k, dt in [('full_fp16', torch.float16), ('full_bf16', torch.bfloat16)]:
        t = torch.from_numpy(np.float32(inp) / 255.).permute(2, 0, 1)[None].cuda()
        with torch.no_grad(), torch.autocast('cuda', dtype=dt):
            o = m(t)
        o = torch.clamp(o.float(), 0, 1).cpu().permute(0, 2, 3, 1)[0].numpy()
        res[k].append(psnr_matlab(img_as_ubyte(o), gt))
    torch.cuda.empty_cache()
print('peak alloc MiB', torch.cuda.max_memory_allocated() / 2**20)
for k, v in res.items(): print(k, 'mean PSNR %.3f' % np.mean(v), ['%.2f' % a for a in v])
