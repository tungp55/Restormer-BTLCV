"""Shared helpers for the P4 analysis scripts (p4_*.py): where every output PNG / per_image.csv lives, and small I/O helpers.

Nothing here runs a model. All P4 scripts read images that earlier phases already wrote, one image at a time (RAM-safe).

RUNS maps a short key -> (experiment id, attempt, label, number of images). The attempt ids are the valid attempts of
results/experiments.csv (checked at import time), so every figure can be traced back to runs/<exp>/<attempt>/.
"""
import csv
import json
import os

import cv2
import numpy as np

cv2.setNumThreads(1)

BTL = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
RES = os.path.join(BTL, 'results')
FIG = os.path.join(RES, 'figures')
DATA = os.path.join(BTL, 'Restormer/Motion_Deblurring/Datasets/test/GoPro')
SUBSET = [l.strip() for l in open(os.path.join(BTL, 'runs/E05_gopro_tile_sweep/subset_files.txt')) if l.strip()]
H, W = 720, 1280

# key: (exp_id, attempt, label, n_images)
RUNS = {
    # full-size models, whole GoPro test set (1111 images)
    'R_full': ('E04_gopro_eval_fullframe_fp16', '2026-11-29_22-10-03', 'Restormer full-frame fp16', 1111),
    'R_t720': ('E03_gopro_eval_pretrained', '2026-11-29_17-43-43', 'Restormer tile 720/64 fp32', 1111),
    'R_t384': ('E09_gopro_tile384_full', '2026-11-30_11-59-55', 'Restormer tile 384/64 fp32', 1111),
    'MPR': ('E06_gopro_eval_mprnet', '2026-11-30_08-12-16', 'MPRNet full-frame fp16', 1111),
    'NAF': ('E07_gopro_eval_nafnet', '2026-11-30_09-01-47', 'NAFNet-w64 + TLC full-frame fp16', 1111),
    # 112-image subset (E05 subset): baselines with / without tiling
    'NAF_noTLC': ('E07c_gopro_eval_nafnet_noTLC_subset112', '2026-11-30_09-29-00', 'NAFNet no TLC full-frame fp16', 112),
    'NAF_noTLC_t384': ('E10_baselines_tile_subset112', '2026-11-30_11-36-01', 'NAFNet no TLC tile 384/64 fp16', 112),
    'NAF_noTLC_t720': ('E10_baselines_tile_subset112', '2026-11-30_11-39-05', 'NAFNet no TLC tile 720/64 fp16', 112),
    'NAF_TLC_fp32': ('E07d_gopro_eval_nafnet_fp32_subset112', '2026-11-30_09-31-36', 'NAFNet + TLC full-frame fp32', 112),
    'MPR_full112': ('E10_baselines_tile_subset112', '2026-11-30_11-41-40', 'MPRNet full-frame fp16 (112)', 112),
    'MPR_t384': ('E10_baselines_tile_subset112', '2026-11-30_11-46-44', 'MPRNet tile 384/64 fp16', 112),
    'MPR_t720': ('E10_baselines_tile_subset112', '2026-11-30_11-54-26', 'MPRNet tile 720/64 fp16', 112),
    'R_full112': ('E05_gopro_tile_sweep', '2026-11-29_23-31-47', 'Restormer full-frame fp16 (112)', 112),
    'R_t384_112': ('E05_gopro_tile_sweep', '2026-11-29_22-59-56', 'Restormer tile 384/64 fp32 (112)', 112),
    'R_t720_112': ('E05_gopro_tile_sweep', '2026-11-29_23-20-09', 'Restormer tile 720/64 fp32 (112)', 112),
    # P3 small Restormer (3.8 M, 20k iter), full-frame fp16 on 112 images
    'S_E11a': ('E11_gopro_small_L1', '2026-11-30_22-33-17', 'E11 small L1 seed 100', 112),
    'S_E11b': ('E11_gopro_small_L1', '2026-12-01_00-14-56', 'E11 small L1 seed 200', 112),
    'S_E12': ('E12_gopro_small_L1_fft', '2026-12-01_01-55-12', 'E12 small L1+FFT', 112),
    'S_E13': ('E13_gopro_small_plainffn', '2026-12-01_03-35-19', 'E13 small plain FFN', 112),
    'S_E14': ('E14_gopro_small_nodwattn', '2026-12-01_04-47-32', 'E14 small MDTA no dwconv', 112),
    # P3 small models, tile 384/64 fp32 (E11c, same checkpoints)
    'S_E11a_t384': ('E11c_p3_eval_tile384', '2026-12-01_06-18-32', 'E11 seed 100 tile 384', 112),
    'S_E11b_t384': ('E11c_p3_eval_tile384', '2026-12-01_06-22-30', 'E11 seed 200 tile 384', 112),
    'S_E12_t384': ('E11c_p3_eval_tile384', '2026-12-01_06-26-28', 'E12 tile 384', 112),
    'S_E13_t384': ('E11c_p3_eval_tile384', '2026-12-01_06-30-26', 'E13 tile 384', 112),
    'S_E14_t384': ('E11c_p3_eval_tile384', '2026-12-01_06-33-50', 'E14 tile 384', 112),
}

# colours: reference palette slots in fixed order (blue, orange, violet, aqua), validated with validate_palette.js
SURF, INK, INK2, GRID, MUTED = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df', '#8a8984'
C_BLUE, C_ORANGE, C_VIOLET, C_AQUA = '#2a78d6', '#eb6834', '#6250d6', '#1baf7a'


def run_dir(key):
    exp, att, _, _ = RUNS[key]
    return os.path.join(BTL, 'runs', exp, att)


def img_dir(key):
    """Directory with the output PNGs of a run (Restormer outputs and baseline outputs live in different places, git-ignored)."""
    exp, att, _, _ = RUNS[key]
    for base in ('Restormer/Motion_Deblurring/results', 'baselines/results'):
        d = os.path.join(BTL, base, exp, att, 'GoPro')
        if os.path.isdir(d):
            return d
    raise FileNotFoundError(f'no output PNG dir for {key}')


def metrics(key):
    return json.load(open(os.path.join(run_dir(key), 'metrics.json')))


def per_image(key, col='psnr'):
    return {r['name']: float(r[col]) for r in csv.DictReader(open(os.path.join(run_dir(key), 'per_image.csv')))}


def check_runs():
    """Every attempt used must be valid=yes in experiments.csv and have its PNG directory."""
    ok = {(r['exp_id'], r['attempt']) for r in csv.DictReader(open(os.path.join(RES, 'experiments.csv'))) if r['valid'] == 'yes'}
    for k, (exp, att, _, _) in RUNS.items():
        assert (exp, att) in ok, f'{k}: {exp}/{att} not valid=yes'
        img_dir(k)


def read_rgb(path):
    """uint8 RGB HxWx3 -> float32 in [0, 1]."""
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    assert im is not None, path
    return im[:, :, ::-1].astype(np.float32) / 255.0


def read_input(name):
    return read_rgb(os.path.join(DATA, 'input', name + '.png'))


def read_gt(name):
    return read_rgb(os.path.join(DATA, 'target', name + '.png'))


def read_out(key, name):
    return read_rgb(os.path.join(img_dir(key), name + '.png'))


def luma(rgb):
    """BT.601 luma of an RGB float image (spectra and sharpness statistics use luma only)."""
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)


def sequence(name):
    return name.split('-')[0]


def tile_windows(size=384, overlap=64, length=None):
    """Window start positions along one axis, as in Restormer's tiling code used by E03-E09 (last window shifted back to the border)."""
    stride = size - overlap
    starts = list(range(0, length - size + 1, stride))
    if starts[-1] + size < length:
        starts.append(length - size)
    return starts


if __name__ == '__main__':
    check_runs()
    print('all runs OK;', len(RUNS), 'keys; subset', len(SUBSET))
    print('tile 384/64 y starts', tile_windows(384, 64, H), 'x starts', tile_windows(384, 64, W))
