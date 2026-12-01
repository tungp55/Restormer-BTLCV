"""P4 / task 1: qualitative comparison figures on GoPro test (input, GT, Restormer full-frame, Restormer tile 384, MPRNet, NAFNet+TLC).

CPU only; reads the PNGs written by E04, E09, E06, E07 (no model is run). Images are chosen from the per-image PSNR of the 1111-image runs by fixed rules
(not by eye), all 4 outputs use the same 1111-image protocol as the main tables:
  best_gain       largest PSNR gain of Restormer full-frame (E04) over the blurry input
  typical         the image whose rank percentiles of [E04 gain over input, tile-384 minus full-frame] are both closest to 50% (sum of |pct - 0.5|)
  hardest         lowest mean PSNR over the four outputs (also the image where MPRNet is worse than the input)
  worst_tile_loss most negative PSNR(E09 tile 384) - PSNR(E04 full-frame)
  best_tile_gain  most positive of the same difference (contrast case for the tile phenomenon)
Each figure: row 1 whole image (PSNR in the title), row 2 zoomed crop, row 3 error map |output - GT| (mean over RGB) of the whole image, row 4 error map of the crop.
All error maps of a figure share ONE colour scale (vmax = 99.5th percentile of the error of the four restored outputs; the blurry input saturates).
The crop (192 x 192 px, native resolution) is where the four restored outputs disagree most: per-pixel std over the 4 outputs, 192-px box mean, argmax on a 16-px grid.
Writes results/figures/P4_qual_<rule>.png and results/P4_qualitative_selection.csv. Usage (env restormer): python scripts/p4_qualitative.py
"""
import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402
from p4_common import FIG, INK, INK2, RES, SURF, H, W, check_runs, per_image, read_gt, read_input, read_out  # noqa: E402

COLS = [('input', 'Input (blurry)'), ('gt', 'Ground truth'), ('R_full', 'Restormer\nfull-frame'), ('R_t384', 'Restormer\ntile 384/64'),
        ('MPR', 'MPRNet'), ('NAF', 'NAFNet + TLC')]
OUTS = ['R_full', 'R_t384', 'MPR', 'NAF']
CROP = 192


def percentile_rank(x):
    return np.argsort(np.argsort(x)) / (len(x) - 1)


def select():
    p = {k: per_image(k) for k in OUTS}
    inp = per_image('R_full', 'input_psnr')
    names = sorted(inp)
    gain = np.array([p['R_full'][n] - inp[n] for n in names])
    delta = np.array([p['R_t384'][n] - p['R_full'][n] for n in names])
    mean4 = np.array([np.mean([p[k][n] for k in OUTS]) for n in names])
    typical = np.abs(percentile_rank(gain) - 0.5) + np.abs(percentile_rank(delta) - 0.5)
    chosen = {}
    for rule, idx in [('best_gain', int(gain.argmax())), ('hardest', int(mean4.argmin())), ('worst_tile_loss', int(delta.argmin())),
                      ('best_tile_gain', int(delta.argmax()))]:
        chosen[rule] = names[idx]
    for i in np.argsort(typical):
        if names[i] not in chosen.values():
            chosen['typical'] = names[i]
            break
    info = dict(gain_median=float(np.median(gain)), delta_median=float(np.median(delta)))
    return chosen, p, inp, info


def pick_crop(outs):
    std = np.stack(outs).std(0).mean(2)
    box = cv2.boxFilter(std, -1, (CROP, CROP), normalize=True, borderType=cv2.BORDER_CONSTANT)
    best, pos = -1, (0, 0)
    for y in range(0, H - CROP + 1, 16):
        for x in range(0, W - CROP + 1, 16):
            v = box[y + CROP // 2, x + CROP // 2]
            if v > best:
                best, pos = v, (y, x)
    return pos


def figure(rule, name, p, inp_psnr):
    img = {'input': read_input(name), 'gt': read_gt(name)}
    for k in OUTS:
        img[k] = read_out(k, name)
    y0, x0 = pick_crop([img[k] for k in OUTS])
    err = {k: np.abs(img[k] - img['gt']).mean(2) for k in ['input'] + OUTS}
    vmax = float(np.percentile(np.stack([err[k] for k in OUTS]), 99.5))
    fig, axs = plt.subplots(4, 6, figsize=(13, 7.6), facecolor=SURF)
    th = lambda a: cv2.resize(a, (W // 3, H // 3), interpolation=cv2.INTER_AREA)  # noqa: E731
    sl = (slice(y0, y0 + CROP), slice(x0, x0 + CROP))
    psnr_crop = {}
    for j, (k, title) in enumerate(COLS):
        full = img[k]
        axs[0, j].imshow(np.clip(th(full), 0, 1))
        axs[0, j].add_patch(plt.Rectangle((x0 / 3, y0 / 3), CROP / 3, CROP / 3, fill=False, ec='#ffd84a', lw=1.3))
        ps = inp_psnr[name] if k == 'input' else (p[k][name] if k in p else None)
        axs[0, j].set_title(title + (f'\n{ps:.2f} dB' if ps is not None else '\n'), fontsize=9, color=INK)
        crop = np.clip(full[sl], 0, 1)
        axs[1, j].imshow(crop, interpolation='nearest')
        if k != 'gt':
            mse = float(((img[k][sl] - img['gt'][sl]) ** 2).mean())
            psnr_crop[k] = 10 * np.log10(1 / max(mse, 1e-12))
            axs[1, j].set_title(f'crop {psnr_crop[k]:.2f} dB', fontsize=8, color=INK2)
        if k != 'gt':
            axs[2, j].imshow(th(err[k]), cmap='magma', vmin=0, vmax=vmax)
            axs[3, j].imshow(err[k][sl], cmap='magma', vmin=0, vmax=vmax, interpolation='nearest')
    # colour bar in the GT column of the error rows
    for r in (2, 3):
        ax = axs[r, 1]
        ax.axis('off')
        cax = ax.inset_axes([0.15, 0.42, 0.7, 0.14])
        cax.imshow(np.linspace(0, 1, 256)[None, :], cmap='magma', aspect='auto', extent=[0, vmax, 0, 1])
        cax.set_yticks([])
        cax.tick_params(labelsize=7, colors=INK2)
        cax.set_xticks([0, vmax / 2, vmax])
        cax.set_xticklabels(['0', f'{vmax / 2:.2f}', f'{vmax:.2f}'])
        ax.set_title('|output - GT| (0-1 scale,\nsame scale in every panel)', fontsize=7.5, color=INK2, y=0.5, va='bottom')
    for ax in axs.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    for r, lab in enumerate(['whole image', f'crop {CROP}x{CROP} at (x={x0}, y={y0})', 'error, whole image', 'error, crop']):
        axs[r, 0].set_ylabel(lab, fontsize=8, color=INK2)
    fig.suptitle(f'{name}  ({rule.replace("_", " ")})', fontsize=10.5, color=INK, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=0.6, w_pad=0.3)
    path = os.path.join(FIG, f'P4_qual_{rule}.png')
    fig.savefig(path, dpi=90, facecolor=SURF)
    plt.close(fig)
    shrink(path)
    return dict(rule=rule, name=name, input_psnr=inp_psnr[name], **{f'psnr_{k}': p[k][name] for k in OUTS}, crop_y=y0, crop_x=x0, err_vmax=vmax,
                **{f'crop_psnr_{k}': psnr_crop[k] for k in ['input'] + OUTS})


def shrink(path, limit=1_000_000):
    """Keep figures git-friendly: lossless re-save; if still > limit, 256-colour adaptive palette (no dithering)."""
    im = Image.open(path).convert('RGB')
    im.save(path, optimize=True)
    if os.path.getsize(path) > limit:
        im.quantize(256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(path, optimize=True)
    print('wrote', path, os.path.getsize(path) // 1024, 'KiB')


def main():
    check_runs()
    os.makedirs(FIG, exist_ok=True)
    chosen, p, inp, info = select()
    print('median gain over input (E04):', info['gain_median'], ' median tile - full:', info['delta_median'])
    rows = []
    for rule in ['best_gain', 'typical', 'hardest', 'worst_tile_loss', 'best_tile_gain']:
        print(rule, chosen[rule])
        rows.append(figure(rule, chosen[rule], p, inp))
    with open(os.path.join(RES, 'P4_qualitative_selection.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items() if k in ('rule', 'name', 'input_psnr', 'psnr_R_full', 'psnr_R_t384', 'psnr_MPR', 'psnr_NAF')})


if __name__ == '__main__':
    main()
