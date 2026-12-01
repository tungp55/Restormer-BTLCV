"""E16d helper: compare the PNGs written by the official Restormer test script (Restormer/Denoising/results/Gaussian_Color_Denoising/
<blind|non_blind>/<dataset>/<sigma>/) with the PNGs of our wrapper (E16 = blind, E16b = non-blind; last valid attempt each),
image by image, and recompute the official PSNR (Restormer/Denoising/utils.calculate_psnr) from the official PNGs.
Writes a flat metrics JSON: per (model_type, dataset, sigma): n images, n bit-identical, max |pixel difference|, official PSNR,
wrapper PSNR (from the E16/E16b metrics.json), and the difference."""
import argparse
import csv
import json
import math
import os
from glob import glob

import cv2
import numpy as np
from natsort import natsorted

BTL = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
OFFICIAL = os.path.join(BTL, 'Restormer/Denoising/results/Gaussian_Color_Denoising')
GT = os.path.join(BTL, 'Restormer/Denoising/Datasets/test')
CASES = [('blind', 'E16_gaussian_color_restormer_blind', [15, 25, 50]), ('non_blind', 'E16b_gaussian_color_restormer_nonblind', [25])]


def last_valid(exp):
    rows = [r for r in csv.DictReader(open(os.path.join(BTL, 'results', 'experiments.csv'))) if r['exp_id'] == exp and r['valid'] == 'yes']
    r = rows[-1]
    return os.path.join(BTL, r['run_dir']), json.loads(r['metrics']), r['attempt']


def official_psnr(a, b):  # = Restormer/Denoising/utils.calculate_psnr(border=0)
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 20 * math.log10(255.0 / math.sqrt(mse))


def read(p):
    return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)


ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
args = ap.parse_args()
res = {}
for mtype, exp, sigmas in CASES:
    run_dir, m, attempt = last_valid(exp)
    mine = os.path.join(BTL, 'Restormer/Denoising/results', exp, attempt)
    for ds in ['CBSD68', 'Kodak', 'McMaster']:
        for s in sigmas:
            off = {os.path.splitext(os.path.basename(f))[0]: f for f in glob(os.path.join(OFFICIAL, mtype, ds, str(s), '*'))}
            gts = natsorted(glob(os.path.join(GT, ds, '*.png')) + glob(os.path.join(GT, ds, '*.tif')))
            assert len(off) == len(gts), (mtype, ds, s, len(off), len(gts))
            n_same, max_d, ps = 0, 0, []
            for g in gts:
                stem = os.path.splitext(os.path.basename(g))[0]
                a, b = read(off[stem]), read(os.path.join(mine, ds, str(s), stem + '.png'))
                d = int(np.abs(a.astype(np.int16) - b.astype(np.int16)).max())
                n_same += d == 0
                max_d = max(max_d, d)
                ps.append(official_psnr(read(g), a))
            k = f'{mtype}_{ds.lower()}_s{s}'
            res.update({f'{k}_n': len(gts), f'{k}_n_identical': int(n_same), f'{k}_max_abs_pixel_diff': max_d,
                        f'{k}_psnr_official_png': round(float(np.mean(ps)), 4), f'{k}_psnr_wrapper': m[f'{ds.lower()}_s{s}_psnr'],
                        f'{k}_psnr_diff': round(float(np.mean(ps)) - m[f'{ds.lower()}_s{s}_psnr'], 6)})
            print(f'{mtype:9s} {ds:9s} s{s}: {n_same}/{len(gts)} images bit-identical, max |diff| {max_d}, PSNR official-PNG {np.mean(ps):.4f} vs wrapper {m[f"{ds.lower()}_s{s}_psnr"]:.4f}', flush=True)
json.dump(res, open(args.out, 'w'), indent=2)
