"""Tiled version of Restormer/Motion_Deblurring/test.py for GPUs that cannot fit a full 1280x720 frame.

Same CLI / output layout as test.py (--input_dir, --result_dir, --weights, --dataset; images are written
to <result_dir>/<dataset>/<name>.png), plus --tile and --tile_overlap. Run it from Restormer/Motion_Deblurring
(it reads Options/Deblurring_Restormer.yml and ./pretrained_models/ relative to the cwd, like test.py).

Pipeline per image: load RGB -> /255 -> reflect-pad to a multiple of 8 (as test.py) -> split into
tile x tile windows with stride = tile - tile_overlap (the last window is shifted back so it ends at the
image border; windows larger than the image are clipped) -> run the model on each window -> blend windows with
linear ramps over the overlap (weights normalised per pixel) -> crop -> clamp(0,1) -> img_as_ubyte -> save.

Extra options (added for E04/E05):
  --precision fp32|fp16   fp16 = torch.autocast(float16) around the model forward (fp32 weights, default fp32)
  --full_frame            no tiling: ONE forward pass on the whole (padded) image, like test.py; --tile/--tile_overlap ignored
  --file_list FILE        only process the images whose stem (or file name) is listed, one per line ('#' = comment)
  --timing_json FILE      write per-run timing of the image loop (excludes model loading) + number of windows
Extra option (added for E08):
  --last_window shift|partial   what to do with the last window of an axis when the stride does not divide the length.
                          shift (default, E03-E05): move it back so it ends at the border -> it overlaps its neighbour by
                                MORE than --tile_overlap (e.g. tile 384 / overlap 0 on 1280 px: starts 0, 384, 768, 896).
                          partial: keep the stride grid and clip the last window at the border (smaller last window) ->
                                with --tile_overlap 0 the windows are strictly disjoint (no averaging at all).

Extra option (added for P3):
  --config FILE           YAML whose `network_g` describes the network (default Options/Deblurring_Restormer.yml = the paper model).
                          A `type` other than Restormer (e.g. RestormerPlainFFN) is built through BTL/ext (see ext/__init__.py).
                          Use together with --weights <checkpoint trained with that config>.

NOTE: tiling is NOT numerically identical to full-frame inference: Restormer's transposed attention uses
global (per-tile) channel statistics, and borders of a tile see reflect/zero context instead of real pixels.
"""
import argparse
import json
import os
import time
from glob import glob

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from natsort import natsorted
from skimage import img_as_ubyte
from tqdm import tqdm

from basicsr.models.archs.restormer_arch import Restormer

parser = argparse.ArgumentParser(description='Tiled single-image motion deblurring using Restormer')
parser.add_argument('--input_dir', default='./Datasets/', type=str)
parser.add_argument('--result_dir', default='./results/', type=str)
parser.add_argument('--weights', default='./pretrained_models/motion_deblurring.pth', type=str)
parser.add_argument('--config', default='Options/Deblurring_Restormer.yml', type=str,
                    help='YAML with network_g (default: paper Restormer); custom types are built through BTL/ext')
parser.add_argument('--dataset', default='GoPro', type=str)
parser.add_argument('--tile', default=720, type=int, help='tile side in pixels (multiple of 8)')
parser.add_argument('--tile_overlap', default=64, type=int, help='nominal overlap in pixels; stride = tile - overlap')
parser.add_argument('--precision', default='fp32', choices=['fp32', 'fp16'],
                    help='fp16: torch.autocast(float16) around the forward pass')
parser.add_argument('--last_window', default='shift', choices=['shift', 'partial'],
                    help='shift: last window moved back to end at the border (default); partial: last window clipped (smaller)')
parser.add_argument('--full_frame', action='store_true', help='no tiling: one forward pass on the whole padded image')
parser.add_argument('--file_list', default=None, help='text file with image stems (or file names), one per line')
parser.add_argument('--timing_json', default=None, help='write timing of the image loop here')
args = parser.parse_args()
assert args.full_frame or (args.tile % 8 == 0 and 0 <= args.tile_overlap < args.tile)

x = yaml.load(open(args.config, mode='r'), Loader=yaml.CLoader)
net_type = x['network_g'].pop('type')
if net_type == 'Restormer':  # paper architecture: exactly the original code path
    model = Restormer(**x['network_g'])
else:  # P3 variants (RestormerPlainFFN, RestormerNoDWAttn): BTL/ext, no change to Restormer/
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
    import ext
    model = ext.build_network({'type': net_type, **x['network_g']})
model.load_state_dict(torch.load(args.weights)['params'])
_mode = 'full-frame' if args.full_frame else f'tiled: tile={args.tile} overlap={args.tile_overlap} last_window={args.last_window}'
print('===>Testing using weights: ', args.weights, f'| {_mode} | precision={args.precision}')
model.cuda().eval()


def forward(x):
    """Model forward, optionally under fp16 autocast; returns float32 (still on GPU)."""
    with torch.autocast('cuda', dtype=torch.float16, enabled=(args.precision == 'fp16')):
        return model(x).float()


def windows_1d(length, tile, stride):
    """Windows [(start, size), ...] covering [0, length) along one axis. A length <= tile gives one window of that length."""
    if length <= tile:
        return [(0, length)]
    if args.last_window == 'shift':  # last window shifted back to end at the border (E03-E05)
        return [(p, tile) for p in list(range(0, length - tile, stride)) + [length - tile]]
    st = [0]  # 'partial': stride grid, last window clipped at the border
    while st[-1] + tile < length:
        st.append(st[-1] + stride)
    return [(p, min(tile, length - p)) for p in st]


def ramp_1d(win, i):
    """1D blending weights of window i: linear ramps over the overlap with the previous / next window (all 1 if disjoint)."""
    st, size = win[i]
    w = np.ones(size, np.float32)
    if i > 0:  # overlap with the previous window: [st, prev_end)
        ov = win[i - 1][0] + win[i - 1][1] - st
        w[:ov] = np.minimum(w[:ov], (np.arange(ov, dtype=np.float32) + 1) / (ov + 1))
    if i < len(win) - 1:  # overlap with the next window: [next_start, end)
        ov = st + size - win[i + 1][0]
        w[size - ov:] = np.minimum(w[size - ov:], (np.arange(ov, 0, -1, dtype=np.float32)) / (ov + 1))
    return w


def layout(H, W):
    """(windows along y, windows along x); all windows are the Cartesian product of the two axes."""
    stride = args.tile - args.tile_overlap
    return windows_1d(H, args.tile, stride), windows_1d(W, args.tile, stride)


def n_windows(H, W):
    if args.full_frame:
        return 1
    wy, wx = layout(H, W)
    return len(wy) * len(wx)


def coverage(H, W):
    """(mean number of windows covering a pixel, fraction of pixels covered by >= 2 windows) for an H x W image."""
    if args.full_frame:
        return 1.0, 0.0
    cnt = []
    for win, L in zip(layout(H, W), (H, W)):
        c = np.zeros(L)
        for p, size in win:
            c[p:p + size] += 1
        cnt.append(c)  # coverage count is the outer product of the two 1D counts (the windows form a grid)
    return float(cnt[0].mean() * cnt[1].mean()), float(1 - (cnt[0] == 1).mean() * (cnt[1] == 1).mean())


@torch.no_grad()
def restore_full(img):  # no tiling, exactly one forward pass over the whole image (test.py behaviour)
    return forward(img).cpu()


@torch.no_grad()
def restore_tiled(img):  # img: 1x3xHxW cuda float, H, W multiples of 8
    _, c, H, W = img.shape
    wy, wx = layout(H, W)
    out = np.zeros((c, H, W), np.float32)
    acc = np.zeros((1, H, W), np.float32)
    for iy, (y0, th) in enumerate(wy):
        for ix, (x0, tw) in enumerate(wx):
            w = (ramp_1d(wy, iy)[:, None] * ramp_1d(wx, ix)[None, :])[None]
            patch = forward(img[:, :, y0:y0 + th, x0:x0 + tw]).cpu().numpy()[0]
            out[:, y0:y0 + th, x0:x0 + tw] += patch * w
            acc[:, y0:y0 + th, x0:x0 + tw] += w
    return torch.from_numpy(out / acc)[None]


factor = 8
result_dir = os.path.join(args.result_dir, args.dataset)
os.makedirs(result_dir, exist_ok=True)
inp_dir = os.path.join(args.input_dir, 'test', args.dataset, 'input')
files = natsorted(glob(os.path.join(inp_dir, '*.png')) + glob(os.path.join(inp_dir, '*.jpg')))
if args.file_list:
    want = [os.path.splitext(l.strip())[0] for l in open(args.file_list) if l.strip() and not l.lstrip().startswith('#')]
    by_stem = {os.path.splitext(os.path.basename(f))[0]: f for f in files}
    missing = [w for w in want if w not in by_stem]
    assert not missing, f'{len(missing)} names from --file_list not found in {inp_dir}: {missing[:5]}'
    assert len(set(want)) == len(want), 'duplicate entries in --file_list'
    files = [by_stem[w] for w in want]
    print(f'===>--file_list {args.file_list}: {len(files)} images')
loop_times, windows, cov = [], set(), set()
with torch.no_grad():
    for file_ in tqdm(files):
        t_img = time.perf_counter()
        torch.cuda.empty_cache()
        img = np.float32(cv2.cvtColor(cv2.imread(file_), cv2.COLOR_BGR2RGB)) / 255.
        input_ = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).cuda()

        h, w = input_.shape[2], input_.shape[3]
        H, W = ((h + factor) // factor) * factor, ((w + factor) // factor) * factor
        padh = H - h if h % factor != 0 else 0
        padw = W - w if w % factor != 0 else 0
        input_ = F.pad(input_, (0, padw, 0, padh), 'reflect')

        windows.add(n_windows(input_.shape[2], input_.shape[3]))
        cov.add(coverage(input_.shape[2], input_.shape[3]))
        restored = (restore_full(input_) if args.full_frame else restore_tiled(input_))[:, :, :h, :w]
        restored = torch.clamp(restored, 0, 1).permute(0, 2, 3, 1).squeeze(0).numpy()
        out_path = os.path.join(result_dir, os.path.splitext(os.path.split(file_)[-1])[0] + '.png')
        cv2.imwrite(out_path, cv2.cvtColor(img_as_ubyte(restored), cv2.COLOR_RGB2BGR))
        loop_times.append(time.perf_counter() - t_img)  # read + pad + forward(s) + blend + PNG write; `.cpu()` already synced

if args.timing_json:
    t = np.array(loop_times)
    json.dump({'n_images': len(t), 'loop_s_total': float(t.sum()), 'loop_s_per_image': float(t.mean()),
               'loop_s_median': float(np.median(t)), 'loop_s_first': float(t[0]),
               'loop_s_per_image_excl_first': float(t[1:].mean()) if len(t) > 1 else float(t[0]),
               'windows_per_image': sorted(windows), 'last_window': args.last_window,
               'mean_coverage': max(c[0] for c in cov), 'frac_px_multi_covered': max(c[1] for c in cov)}, open(args.timing_json, 'w'), indent=2)
