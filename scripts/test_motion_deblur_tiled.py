"""Tiled version of Restormer/Motion_Deblurring/test.py for GPUs that cannot fit a full 1280x720 frame.

Same CLI / output layout as test.py (--input_dir, --result_dir, --weights, --dataset; images are written
to <result_dir>/<dataset>/<name>.png), plus --tile and --tile_overlap. Run it from Restormer/Motion_Deblurring
(it reads Options/Deblurring_Restormer.yml and ./pretrained_models/ relative to the cwd, like test.py).

Pipeline per image: load RGB -> /255 -> reflect-pad to a multiple of 8 (as test.py) -> split into
tile x tile windows with stride = tile - tile_overlap (the last window is shifted back so it ends at the
image border; windows larger than the image are clipped) -> run the model on each window -> blend windows with
linear ramps over the overlap (weights normalised per pixel) -> crop -> clamp(0,1) -> img_as_ubyte -> save.

NOTE: tiling is NOT numerically identical to full-frame inference: Restormer's transposed attention uses
global (per-tile) channel statistics, and borders of a tile see reflect/zero context instead of real pixels.
"""
import argparse
import os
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
parser.add_argument('--dataset', default='GoPro', type=str)
parser.add_argument('--tile', default=720, type=int, help='tile side in pixels (multiple of 8)')
parser.add_argument('--tile_overlap', default=64, type=int, help='nominal overlap in pixels; stride = tile - overlap')
args = parser.parse_args()
assert args.tile % 8 == 0 and 0 <= args.tile_overlap < args.tile

x = yaml.load(open('Options/Deblurring_Restormer.yml', mode='r'), Loader=yaml.CLoader)
x['network_g'].pop('type')
model = Restormer(**x['network_g'])
model.load_state_dict(torch.load(args.weights)['params'])
print('===>Testing using weights: ', args.weights, f'| tiled: tile={args.tile} overlap={args.tile_overlap}')
model.cuda().eval()


def starts(length, tile, stride):
    """Window start positions covering [0, length); last window shifted back to end at the border."""
    if length <= tile:
        return [0], length
    s = list(range(0, length - tile, stride)) + [length - tile]
    return s, tile


def ramp_1d(st, i, n, size):
    """1D blending weights for window i of n (starts st, window size `size`)."""
    w = np.ones(size, np.float32)
    if i > 0:  # overlap with the previous window: [st[i], st[i-1] + size)
        ov = st[i - 1] + size - st[i]
        w[:ov] = np.minimum(w[:ov], (np.arange(ov, dtype=np.float32) + 1) / (ov + 1))
    if i < n - 1:  # overlap with the next window: [st[i+1], st[i] + size)
        ov = st[i] + size - st[i + 1]
        w[size - ov:] = np.minimum(w[size - ov:], (np.arange(ov, 0, -1, dtype=np.float32)) / (ov + 1))
    return w


@torch.no_grad()
def restore_tiled(img):  # img: 1x3xHxW cuda float, H, W multiples of 8
    _, c, H, W = img.shape
    stride = args.tile - args.tile_overlap
    ys, th = starts(H, args.tile, stride)
    xs, tw = starts(W, args.tile, stride)
    out = np.zeros((c, H, W), np.float32)
    acc = np.zeros((1, H, W), np.float32)
    for iy, y0 in enumerate(ys):
        wy = ramp_1d(ys, iy, len(ys), th)
        for ix, x0 in enumerate(xs):
            wx = ramp_1d(xs, ix, len(xs), tw)
            w = (wy[:, None] * wx[None, :])[None]
            patch = model(img[:, :, y0:y0 + th, x0:x0 + tw]).float().cpu().numpy()[0]
            out[:, y0:y0 + th, x0:x0 + tw] += patch * w
            acc[:, y0:y0 + th, x0:x0 + tw] += w
    return torch.from_numpy(out / acc)[None]


factor = 8
result_dir = os.path.join(args.result_dir, args.dataset)
os.makedirs(result_dir, exist_ok=True)
inp_dir = os.path.join(args.input_dir, 'test', args.dataset, 'input')
files = natsorted(glob(os.path.join(inp_dir, '*.png')) + glob(os.path.join(inp_dir, '*.jpg')))
with torch.no_grad():
    for file_ in tqdm(files):
        torch.cuda.empty_cache()
        img = np.float32(cv2.cvtColor(cv2.imread(file_), cv2.COLOR_BGR2RGB)) / 255.
        input_ = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).cuda()

        h, w = input_.shape[2], input_.shape[3]
        H, W = ((h + factor) // factor) * factor, ((w + factor) // factor) * factor
        padh = H - h if h % factor != 0 else 0
        padw = W - w if w % factor != 0 else 0
        input_ = F.pad(input_, (0, padw, 0, padh), 'reflect')

        restored = restore_tiled(input_)[:, :, :h, :w]
        restored = torch.clamp(restored, 0, 1).permute(0, 2, 3, 1).squeeze(0).numpy()
        out_path = os.path.join(result_dir, os.path.splitext(os.path.split(file_)[-1])[0] + '.png')
        cv2.imwrite(out_path, cv2.cvtColor(img_as_ubyte(restored), cv2.COLOR_RGB2BGR))
