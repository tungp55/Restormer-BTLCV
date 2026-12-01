"""P4 / task 3: frequency analysis of the restored images (output vs GT), radially averaged.

CPU only, streams one image at a time (GT + each model's output PNG, luma channel). No model is run: all outputs already exist
(P3 small-model outputs are the PNGs written by the E11-E14 evaluations, E11c for tile 384).
Writes
    results/P4_spectrum_radial.csv   per model / frequency bin: mean output power, GT power, ratio, error power (mean over images)
    results/P4_spectrum_bands.csv    per model / band: pooled error MSE contribution (luma), share, ratio to the blurry input
    results/figures/P4_spectrum.png
Usage (env restormer):  python scripts/p4_spectrum.py [--all1111]     (--all1111 also runs the four full-size models on all 1111 images)

Definitions. For one image, luma y (BT.601, [0,1]); frequency f = sqrt(fx^2 + fy^2) in cycles/pixel (fx = k/1280, fy = l/720; 0.5 = Nyquist along an axis).
  band error  : e = y_out - y_gt, F = fft2(e) with NO window; by Parseval sum(|F|^2)/N^2 = mean(e^2), so the five bands (wavelength > 32 px,
                16-32, 8-16, 4-8 px, < 4 px, i.e. f < 1/32, 1/32-1/16, 1/16-1/8, 1/8-1/4, >= 1/4) add up exactly to the luma MSE.
                "Pooled" = mean over images of the per-image band MSE (dominated by the hard images, like MSE, not like mean PSNR).
  power ratio : P_out(f) / P_gt(f), each averaged over images; both spectra use a 2-D Hann window (no leakage from the frame border);
                P_out/P_gt < 1 means the output has LESS energy than the sharp GT at that frequency (still blurry), > 1 more (ringing, noise, over-sharpening).
  err / input : radial error power of the model divided by that of the blurry input: how much of the blur error is removed at each frequency.
Only the 112-image subset is common to all models (P3 and E10 models exist only there): all model-to-model comparisons use those 112 images.
"""
import argparse
import csv
import os
import sys

import numpy as np
import scipy.fft as sfft

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402
from p4_common import (FIG, GRID, H, INK, INK2, MUTED, RES, SUBSET, SURF, W, C_AQUA, C_BLUE, C_ORANGE, C_VIOLET,  # noqa: E402
                       check_runs, luma, read_gt, read_input, read_out, sequence)

# model key -> (label, colour, linestyle). 'input' is the blurry image. Colour = model family (fixed order blue, orange, violet, aqua).
MODELS = {
    'input': ('blurry input', MUTED, '-'),
    'R_full': ('Restormer full-frame', C_BLUE, '-'),
    'R_t384': ('Restormer tile 384', C_BLUE, '--'),
    'MPR': ('MPRNet', C_ORANGE, '-'),
    'NAF': ('NAFNet + TLC', C_VIOLET, '-'),
    'NAF_noTLC': ('NAFNet no TLC', C_VIOLET, ':'),
    'NAF_noTLC_t384': ('NAFNet no TLC tile 384', C_VIOLET, '--'),
    'MPR_t384': ('MPRNet tile 384', C_ORANGE, '--'),
    'S_E11a': ('E11 seed 100 (L1)', C_BLUE, '-'),
    'S_E11b': ('E11 seed 200 (L1)', C_BLUE, '--'),
    'S_E12': ('E12 (L1 + FFT)', C_ORANGE, '-'),
    'S_E13': ('E13 plain FFN', C_VIOLET, ':'),
    'S_E14': ('E14 no dwconv', C_AQUA, ':'),
    'S_E11a_t384': ('E11 s100 tile 384', C_BLUE, '-'),
    'S_E11b_t384': ('E11 s200 tile 384', C_BLUE, '--'),
    'S_E12_t384': ('E12 tile 384', C_ORANGE, '-'),
}
BIG4 = ['input', 'R_full', 'R_t384', 'MPR', 'NAF']
BAND_EDGES = [1 / 32, 1 / 16, 1 / 8, 1 / 4]
BAND_NAMES = ['> 32 px', '16-32 px', '8-16 px', '4-8 px', '< 4 px']
NBIN = 64                                           # radial bins over [0, 0.5) cycles/pixel (corners f >= 0.5 only count in the band sums)

fx, fy = np.fft.fftfreq(W), np.fft.fftfreq(H)
R = np.sqrt(fx[None, :] ** 2 + fy[:, None] ** 2)
BAND = np.digitize(R, BAND_EDGES)                  # 0..4
RBIN = np.minimum((R / 0.5 * NBIN).astype(int), NBIN)   # NBIN = corner bin (dropped from plots)
HANN = (np.hanning(H)[:, None] * np.hanning(W)[None, :]).astype(np.float32)
HANN_NORM = float((HANN ** 2).sum())
N = H * W


def get_img(key, name):
    return read_input(name) if key == 'input' else read_out(key, name)


def accumulate(keys, names, tag):
    """Mean radial profiles and pooled band errors, streaming over images."""
    acc = {k: dict(pout=np.zeros(NBIN + 1), perr=np.zeros(NBIN + 1), band=np.zeros(len(BAND_NAMES)), per_img_band=[]) for k in keys}
    pgt = np.zeros(NBIN + 1)
    cnt = np.bincount(RBIN.ravel(), minlength=NBIN + 1).astype(np.float64)
    for i, n in enumerate(names):
        yg = luma(read_gt(n))
        Fg = sfft.fft2(yg * HANN)
        pgt += np.bincount(RBIN.ravel(), weights=(np.abs(Fg) ** 2).ravel() / HANN_NORM, minlength=NBIN + 1) / cnt
        for k in keys:
            yo = luma(get_img(k, n))
            Fo = sfft.fft2(yo * HANN)
            acc[k]['pout'] += np.bincount(RBIN.ravel(), weights=(np.abs(Fo) ** 2).ravel() / HANN_NORM, minlength=NBIN + 1) / cnt
            Fe2 = np.abs(sfft.fft2(yo - yg)) ** 2 / N ** 2               # Parseval: sum = mean(e^2)
            acc[k]['perr'] += np.bincount(RBIN.ravel(), weights=Fe2.ravel() * N, minlength=NBIN + 1) / cnt   # per-pixel-normalised error power
            b = np.bincount(BAND.ravel(), weights=Fe2.ravel(), minlength=len(BAND_NAMES))
            acc[k]['band'] += b
            acc[k]['per_img_band'].append(b)
            if i == 0 and k == keys[0]:
                assert abs(b.sum() - np.mean((yo - yg) ** 2)) < 1e-6 * max(1, b.sum()), 'Parseval check failed'
        if i % 20 == 0:
            print(f'[{tag}] {i}/{len(names)}', flush=True)
    n = len(names)
    for k in keys:
        for f in ('pout', 'perr', 'band'):
            acc[k][f] /= n
        acc[k]['per_img_band'] = np.array(acc[k]['per_img_band'])
    return acc, pgt / n


def write_csv(acc, pgt, tag):
    centers = (np.arange(NBIN) + 0.5) / NBIN * 0.5
    with open(os.path.join(RES, f'P4_spectrum_radial{tag}.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['model', 'f_cycles_per_px', 'power_out', 'power_gt', 'ratio_out_over_gt', 'err_power', 'err_over_input_err'])
        for k, a in acc.items():
            for j in range(NBIN):
                w.writerow([k, f'{centers[j]:.5f}', f'{a["pout"][j]:.6e}', f'{pgt[j]:.6e}', f'{a["pout"][j] / pgt[j]:.5f}',
                            f'{a["perr"][j]:.6e}', f'{a["perr"][j] / acc["input"]["perr"][j]:.5f}'])
    with open(os.path.join(RES, f'P4_spectrum_bands{tag}.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['model', 'band', 'wavelength', 'mse_pooled', 'share_of_model_mse', 'ratio_to_input_band_mse', 'total_mse', 'psnr_from_pooled_mse'])
        for k, a in acc.items():
            tot = a['band'].sum()
            for b, nm in enumerate(BAND_NAMES):
                w.writerow([k, b, nm, f'{a["band"][b]:.6e}', f'{a["band"][b] / tot:.4f}', f'{a["band"][b] / acc["input"]["band"][b]:.4f}',
                            f'{tot:.6e}', f'{10 * np.log10(1 / tot):.3f}'])


def print_tables(acc, tag):
    print(f'\n== band error (pooled luma MSE x1e4), {tag}')
    print(f'{"model":16s} ' + ' '.join(f'{b:>9s}' for b in BAND_NAMES) + '     total  PSNR(pooled)')
    for k, a in acc.items():
        tot = a['band'].sum()
        print(f'{k:16s} ' + ' '.join(f'{1e4 * v:9.3f}' for v in a['band']) + f' {1e4 * tot:9.3f}  {10 * np.log10(1 / tot):6.2f}')


def style(ax):
    ax.set_facecolor(SURF)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=8)


def figure(acc, pgt):
    centers = (np.arange(NBIN) + 0.5) / NBIN * 0.5
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.4), facecolor=SURF)
    big = ['input', 'R_full', 'R_t384', 'MPR', 'NAF']
    small = ['S_E11a', 'S_E11b', 'S_E12', 'S_E13', 'S_E14']

    def lines(ax, keys, quantity):
        for k in keys:
            lab, c, ls = MODELS[k]
            y = acc[k]['pout'][:NBIN] / pgt[:NBIN] if quantity == 'ratio' else acc[k]['perr'][:NBIN] / acc['input']['perr'][:NBIN]
            ax.plot(centers, y, color=c, ls=ls, lw=1.6, label=lab)
        ax.set_xscale('log')
        ax.set_xlim(0.008, 0.5)
        ax.set_xlabel('frequency (cycles/pixel; 0.5 = Nyquist)', fontsize=8.5, color=INK2)

    for ax, keys, row in [(axs[0, 0], big, 0), (axs[1, 0], small, 1)]:
        style(ax)
        lines(ax, keys, 'ratio')
        ax.axhline(1, color=INK2, lw=0.8)
        ax.set_ylabel('output power / GT power', fontsize=8.5, color=INK2)
        ax.set_ylim(0, 1.1)
        ax.legend(fontsize=7.5, frameon=False, loc='lower left')
        ax.set_title(('(a) full-size models' if row == 0 else '(d) small models (P3)') + ': energy retained vs GT', fontsize=9.5, color=INK, loc='left')
    for ax, keys, row in [(axs[0, 1], big[1:], 0), (axs[1, 1], small, 1)]:
        style(ax)
        lines(ax, keys, 'err')
        ax.set_yscale('log')
        ax.yaxis.set_major_locator(FixedLocator([0.05, 0.1, 0.2, 0.4, 0.6, 1.0]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
        ax.set_ylabel('error power / error power of blurry input', fontsize=8.5, color=INK2)
        ax.legend(fontsize=7.5, frameon=False, loc='upper left')
        ax.set_title(('(b) ' if row == 0 else '(e) ') + 'share of the blur error that remains', fontsize=9.5, color=INK, loc='left')
    # (c) tile 384 vs full-frame, per band, several model families: relative change of the band error (%)
    ax = axs[0, 2]
    style(ax)
    fam = [('Restormer', 'R_full', 'R_t384', C_BLUE), ('NAFNet no TLC', 'NAF_noTLC', 'NAF_noTLC_t384', C_VIOLET),
           ('MPRNet', 'MPR', 'MPR_t384', C_ORANGE), ('small E11 s100', 'S_E11a', 'S_E11a_t384', C_AQUA)]
    x = np.arange(len(BAND_NAMES))
    wdt = 0.2
    for j, (lab, kf, kt, c) in enumerate(fam):
        r = 100 * (acc[kt]['band'] / acc[kf]['band'] - 1)
        ax.bar(x + (j - 1.5) * wdt, r, wdt * 0.9, color=c, label=lab)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(BAND_NAMES, fontsize=8)
    ax.set_xlabel('wavelength band (low frequency on the left)', fontsize=8.5, color=INK2)
    ax.set_ylabel('change of band error, tile 384 vs full-frame (%)', fontsize=8.5, color=INK2)
    ax.legend(fontsize=7.5, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax.set_title('(c) tiling lowers the error in every band', fontsize=9.5, color=INK, loc='left')
    # (f) E12 vs the two E11 seeds, band by band
    ax = axs[1, 2]
    style(ax)
    m = 0.5 * (acc['S_E11a']['band'] + acc['S_E11b']['band'])
    for k, mk, c, lab, ms in [('S_E11a', 'o', MUTED, 'E11 seed 100', 7), ('S_E11b', 's', INK2, 'E11 seed 200', 7), ('S_E12', 'D', C_ORANGE, 'E12 (L1 + FFT)', 8),
                              ('S_E13', '^', C_VIOLET, 'E13 plain FFN', 7), ('S_E14', 'v', C_AQUA, 'E14 no dwconv', 7)]:
        ax.plot(x, acc[k]['band'] / m, mk, color=c, ms=ms, mec=SURF, mew=1.0, label=lab, ls='none')
    ax.axhline(1, color=INK2, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(BAND_NAMES, fontsize=8)
    ax.set_xlabel('wavelength band', fontsize=8.5, color=INK2)
    ax.set_ylabel('band error / mean of the two E11 seeds', fontsize=8.5, color=INK2)
    ax.legend(fontsize=7.5, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=3)
    ax.set_title('(f) FFT loss vs seed-to-seed spread, per band', fontsize=9.5, color=INK, loc='left')
    fig.tight_layout()
    p = os.path.join(FIG, 'P4_spectrum.png')
    fig.savefig(p, dpi=110, facecolor=SURF)
    plt.close(fig)
    print('wrote', p, os.path.getsize(p) // 1024, 'KiB')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--all1111', action='store_true', help='also run input + the four full-size models on all 1111 images')
    args = ap.parse_args()
    check_runs()
    os.makedirs(FIG, exist_ok=True)
    keys = list(MODELS)
    acc, pgt = accumulate(keys, SUBSET, '112')
    write_csv(acc, pgt, '')
    print_tables(acc, '112 images')
    figure(acc, pgt)
    if args.all1111:
        from p4_common import per_image
        names = sorted(per_image('R_full'))
        acc2, pgt2 = accumulate(BIG4, names, '1111')
        write_csv(acc2, pgt2, '_1111')
        print_tables(acc2, '1111 images')


if __name__ == '__main__':
    main()
