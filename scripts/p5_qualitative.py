"""P5 qualitative figure at sigma = 50: noisy | DRUNet | Restormer (blind) | ground truth, full image (top) and zoomed crop (bottom).

Two images are shown, chosen by a fixed rule (no cherry-picking): for Urban100 and for Kodak the image whose PSNR gain
Restormer - DRUNet at sigma 50 is the MEDIAN of the dataset (per_image.csv of E16 / E17, last valid attempts).
The crop (S x S px) is the window where the two denoised images differ most (largest mean |Restormer - DRUNet|), so it shows
where the models disagree, not where one wins; each panel title has the PSNR of the full image / of the crop.
The noisy image is regenerated with the official protocol (np.random.seed(0); GT/255 + N(0, 50/255), then clipped for display only).

Usage: python scripts/p5_qualitative.py [--sigma 50] [--crop 96]  ->  results/figures/P5_qualitative_sigma50.png
"""
import argparse
import csv
import json
import os

import cv2
import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

BTL = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
ap = argparse.ArgumentParser()
ap.add_argument('--sigma', type=int, default=50)
ap.add_argument('--crop', type=int, default=96)
ap.add_argument('--datasets', default='Urban100,Kodak')
args = ap.parse_args()


def last_valid(exp):
    rows = [r for r in csv.DictReader(open(os.path.join(BTL, 'results', 'experiments.csv'))) if r['exp_id'] == exp and r['valid'] == 'yes']
    r = rows[-1]
    return os.path.join(BTL, r['run_dir']), r['attempt']


def read(p):
    return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)


def psnr(a, b):
    return 10 * np.log10(255. ** 2 / np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))


rd, ra = last_valid('E16_gaussian_color_restormer_blind')
dd, da = last_valid('E17_gaussian_color_drunet')
R_IMG = os.path.join(BTL, 'Restormer/Denoising/results/E16_gaussian_color_restormer_blind', ra)
D_IMG = os.path.join(BTL, 'baselines/results/E17_gaussian_color_drunet', da)


def psnr_by_name(run_dir, ds):
    return {r['name']: float(r['psnr']) for r in csv.DictReader(open(os.path.join(run_dir, 'per_image.csv')))
            if r['dataset'] == ds and int(r['sigma']) == args.sigma}


sel = []
for ds in args.datasets.split(','):
    pr, pd_ = psnr_by_name(rd, ds), psnr_by_name(dd, ds)
    gain = sorted((pr[n] - pd_[n], n) for n in pr)
    g, name = gain[(len(gain) - 1) // 2]  # median gain
    sel.append((ds, name, g))
    print(f'{ds}: median gain {g:+.2f} dB at {name} (range {gain[0][0]:+.2f} .. {gain[-1][0]:+.2f})')

fig, axes = plt.subplots(2 * len(sel), 4, figsize=(9.5, 4.9 * len(sel)), constrained_layout=True)
S = args.crop
for i, (ds, name, g) in enumerate(sel):
    gt_path = next(p for p in (os.path.join(BTL, 'Restormer/Denoising/Datasets/test', ds, name + e) for e in ('.png', '.tif')) if os.path.exists(p))
    gt = read(gt_path)
    img = np.float32(gt) / 255.
    np.random.seed(seed=0)
    img += np.random.normal(0, args.sigma / 255., img.shape)
    noisy = (np.clip(img, 0, 1) * 255).round().astype(np.uint8)
    rest, dru = read(os.path.join(R_IMG, ds, str(args.sigma), name + '.png')), read(os.path.join(D_IMG, ds, str(args.sigma), name + '.png'))
    diff = np.abs(rest.astype(np.float32) - dru.astype(np.float32)).mean(2)
    integ = cv2.integral(diff)
    H, W = diff.shape
    best, (y0, x0) = -1, (0, 0)
    for y in range(0, H - S + 1, 8):
        for x in range(0, W - S + 1, 8):
            v = integ[y + S, x + S] - integ[y, x + S] - integ[y + S, x] + integ[y, x]
            if v > best:
                best, (y0, x0) = v, (y, x)
    panels = [('Noisy', noisy), ('DRUNet', dru), ('Restormer', rest), ('Ground truth', gt)]
    for j, (title, im) in enumerate(panels):
        ax = axes[2 * i, j]
        ax.imshow(im)
        ax.add_patch(plt.Rectangle((x0 - .5, y0 - .5), S, S, fill=False, ec='yellow', lw=1.6))
        ax.set_title(title + ('' if title == 'Ground truth' else f'  {psnr(im, gt):.2f} dB'), fontsize=10)
        ax.axis('off')
        ax = axes[2 * i + 1, j]
        c, cg = im[y0:y0 + S, x0:x0 + S], gt[y0:y0 + S, x0:x0 + S]
        ax.imshow(c, interpolation='nearest')
        ax.set_title('crop' + ('' if title == 'Ground truth' else f'  {psnr(c, cg):.2f} dB'), fontsize=9)
        ax.axis('off')
    axes[2 * i, 0].text(-0.02, 0.5, f'{ds}\n{name}', transform=axes[2 * i, 0].transAxes, rotation=90, va='center', ha='right', fontsize=10)
fig.suptitle(f'Gaussian colour denoising, sigma = {args.sigma} (median-gain image per dataset; crop = where the two models differ most)', fontsize=11)
out = os.path.join(BTL, 'results', 'figures', f'P5_qualitative_sigma{args.sigma}.png')
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=100)
print('wrote', out)
