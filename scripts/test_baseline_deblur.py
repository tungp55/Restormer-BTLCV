"""GoPro deblurring inference for the baselines (MPRNet, NAFNet) with the SAME protocol as Restormer's E03/E04.

    python scripts/test_baseline_deblur.py --model mprnet --input_dir <Datasets> --result_dir <out> --precision fp16
    python scripts/test_baseline_deblur.py --model nafnet --tlc ... --tile 720 --tile_overlap 64 --precision fp32

Per image (same as scripts/test_motion_deblur_tiled.py): read RGB -> /255 -> reflect-pad to a multiple of the model's
factor (8 MPRNet, 16 NAFNet; 1280x720 needs no padding for either) -> forward -> crop -> clamp(0,1) -> img_as_ubyte -> PNG.
Images are read from <input_dir>/test/GoPro/input and written to <result_dir>/GoPro/<name>.png; metrics are then computed
from the PNGs by scripts/eval_psnr_ssim.py (see scripts/baseline_gopro_eval.sh, which glues the two together).

    --tile 0 (default)  full frame: ONE forward pass per image (what the papers do, what E04 did for Restormer)
    --tile N            N x N windows, stride N - tile_overlap, linear-ramp blending (same code as the Restormer script)
    --precision fp16    torch.autocast(float16) around the forward (weights stay fp32), as in E04
    --tlc               NAFNet only: NAFNetLocal = Test-time Local Converter (Chu et al.). NAFNet's official GoPro test
                        config (options/test/GoPro/NAFNet-width64.yml, `type: NAFNetLocal`) uses it, so its published
                        33.69 dB is WITH TLC (full frame, fp32). MPRNet's official test.py: plain model, full frame, output [0].
    --stats_json F      writes model name, params_M, gflops_256, protocol, per-image time (s_per_image = whole loop incl. PNG
                        write, forward_s_per_image = forward only), peak VRAM of torch (allocated / reserved)
Model forward time is measured with cuda.synchronize(); model loading and the complexity count are excluded.
"""
import argparse
import json
import os
import sys
import time
from glob import glob

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from natsort import natsorted
from skimage import img_as_ubyte
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from baseline_models import MODELS, build_model  # noqa: E402
from model_complexity import complexity  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--model', required=True, choices=MODELS)
ap.add_argument('--input_dir', required=True, help='Datasets root containing test/GoPro/{input,target}')
ap.add_argument('--result_dir', required=True)
ap.add_argument('--weights', default='auto', help="'auto' = official GoPro checkpoint (baseline_models.DEFAULT_WEIGHTS)")
ap.add_argument('--dataset', default='GoPro')
ap.add_argument('--tile', default=0, type=int, help='0 = full frame, else window side in pixels (multiple of the factor)')
ap.add_argument('--tile_overlap', default=64, type=int)
ap.add_argument('--precision', default='fp32', choices=['fp32', 'fp16'])
ap.add_argument('--tlc', action='store_true', help='NAFNet only: Test-time Local Converter (NAFNetLocal)')
ap.add_argument('--file_list', default=None, help='text file with image stems, one per line (default: all images)')
ap.add_argument('--stats_json', default=None)
args = ap.parse_args()

model, factor, weights = build_model(args.model, args.weights, tlc=args.tlc)
assert args.tile == 0 or (args.tile % factor == 0 and 0 <= args.tile_overlap < args.tile)
protocol = ('full-frame' if args.tile == 0 else f'tiled {args.tile}/{args.tile_overlap}') + f', {args.precision}' + \
           (', TLC' if args.tlc else '')
print(f'===> {args.model} | weights {weights} | {protocol}', flush=True)
params_M, gflops_256 = complexity(model, 256)  # moves the model to the GPU; 1x3x256x256, 1 multiply-add = 1 FLOP
print(f'===> params {params_M:.2f} M, {gflops_256:.2f} GFLOPs (256x256)', flush=True)

fwd_times = []


@torch.no_grad()
def forward(x):
    """Model forward (optionally fp16 autocast), returns float32 on the GPU. MPRNet returns [stage3, stage2, stage1]."""
    torch.cuda.synchronize()
    t = time.perf_counter()
    with torch.autocast('cuda', dtype=torch.float16, enabled=(args.precision == 'fp16')):
        y = model(x)
    y = (y[0] if isinstance(y, (list, tuple)) else y).float()
    torch.cuda.synchronize()
    fwd_times.append(time.perf_counter() - t)
    return y


# ---- tiling: same window layout and blending as scripts/test_motion_deblur_tiled.py ----
def starts(length, tile, stride):
    """Window starts covering [0, length); the last window is shifted back to end at the border."""
    if length <= tile:
        return [0], length
    return list(range(0, length - tile, stride)) + [length - tile], tile


def ramp_1d(st, i, n, size):
    """Blending weights of window i of n: linear ramps over the overlap with the previous / next window."""
    w = np.ones(size, np.float32)
    if i > 0:
        ov = st[i - 1] + size - st[i]
        w[:ov] = np.minimum(w[:ov], (np.arange(ov, dtype=np.float32) + 1) / (ov + 1))
    if i < n - 1:
        ov = st[i] + size - st[i + 1]
        w[size - ov:] = np.minimum(w[size - ov:], np.arange(ov, 0, -1, dtype=np.float32) / (ov + 1))
    return w


def restore_tiled(img):  # img: 1x3xHxW on the GPU, H and W multiples of `factor`
    _, c, H, W = img.shape
    ys, th = starts(H, args.tile, args.tile - args.tile_overlap)
    xs, tw = starts(W, args.tile, args.tile - args.tile_overlap)
    out, acc = np.zeros((c, H, W), np.float32), np.zeros((1, H, W), np.float32)
    for iy, y0 in enumerate(ys):
        for ix, x0 in enumerate(xs):
            w = (ramp_1d(ys, iy, len(ys), th)[:, None] * ramp_1d(xs, ix, len(xs), tw)[None, :])[None]
            out[:, y0:y0 + th, x0:x0 + tw] += forward(img[:, :, y0:y0 + th, x0:x0 + tw]).cpu().numpy()[0] * w
            acc[:, y0:y0 + th, x0:x0 + tw] += w
    return torch.from_numpy(out / acc)[None]


result_dir = os.path.join(args.result_dir, args.dataset)
os.makedirs(result_dir, exist_ok=True)
inp_dir = os.path.join(args.input_dir, 'test', args.dataset, 'input')
files = natsorted(glob(os.path.join(inp_dir, '*.png')) + glob(os.path.join(inp_dir, '*.jpg')))
if args.file_list:
    want = [os.path.splitext(l.strip())[0] for l in open(args.file_list) if l.strip() and not l.lstrip().startswith('#')]
    by_stem = {os.path.splitext(os.path.basename(f))[0]: f for f in files}
    assert all(w in by_stem for w in want), 'some names of --file_list are not in the input dir'
    files = [by_stem[w] for w in want]
print(f'===> {len(files)} images from {inp_dir} -> {result_dir}', flush=True)

torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()  # peak VRAM of the inference loop only (not of the complexity count)
loop_times = []
for file_ in tqdm(files, mininterval=float(os.environ.get('TQDM_MININTERVAL', 1))):
    t_img = time.perf_counter()
    img = np.float32(cv2.cvtColor(cv2.imread(file_), cv2.COLOR_BGR2RGB)) / 255.
    x = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).cuda()
    h, w = x.shape[2:]
    x = F.pad(x, (0, (-w) % factor, 0, (-h) % factor), 'reflect')
    with torch.no_grad():
        y = (forward(x).cpu() if args.tile == 0 else restore_tiled(x))[:, :, :h, :w]
    y = torch.clamp(y, 0, 1).permute(0, 2, 3, 1).squeeze(0).numpy()
    out_path = os.path.join(result_dir, os.path.splitext(os.path.basename(file_))[0] + '.png')
    cv2.imwrite(out_path, cv2.cvtColor(img_as_ubyte(y), cv2.COLOR_RGB2BGR))
    loop_times.append(time.perf_counter() - t_img)

if args.stats_json:
    n = len(files)
    stats = {'model': args.model, 'protocol': protocol, 'tlc': int(args.tlc), 'tile': args.tile,
             'tile_overlap': args.tile_overlap if args.tile else 0, 'precision': args.precision,
             'weights': os.path.relpath(weights, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')),
             'params_M': round(params_M, 3), 'gflops_256': round(gflops_256, 2), 'n_inference_images': n,
             's_per_image': float(np.mean(loop_times)), 's_per_image_excl_first': float(np.mean(loop_times[1:] or loop_times)),
             'forward_s_per_image': float(np.sum(fwd_times) / n), 'forward_s_median': float(np.median(fwd_times)),
             'forward_calls': len(fwd_times), 'loop_s_total': float(np.sum(loop_times)),
             'peak_vram_torch_allocated_mib': torch.cuda.max_memory_allocated() / 2 ** 20,
             'peak_vram_torch_reserved_mib': torch.cuda.max_memory_reserved() / 2 ** 20}
    json.dump({k: (round(v, 4) if isinstance(v, float) else v) for k, v in stats.items()}, open(args.stats_json, 'w'), indent=2)
