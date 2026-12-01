"""P4 / task 4: accuracy-complexity summary (PSNR vs params, GFLOPs @256x256, seconds/image).

Reads ONLY numbers that already exist in runs/*/metrics.json (no model is run, no image is read):
  psnr, ssim_basicsr, s_per_image (+ precision, tile, windows) from the evaluation run of each configuration;
  params_M and gflops_256 from E07b (Restormer, MPRNet, NAFNet-w64) or from the metrics of the P3 runs (small Restormer).
Two subsets are NEVER mixed on one axis: the table has a `subset` column and the figure has one row per subset
  row 1: all 1111 GoPro test images (E03, E04, E06, E07, E09)
  row 2: the 112-image subset of E05 (every model of the project, including the P3 small models)
PSNR on 112 images is about 0.1 dB lower than on 1111 for the same model (the subset is slightly harder): compare within a row only.
Writes results/P4_accuracy_complexity.{csv,md} and results/figures/P4_accuracy_complexity.png.

Caveats that go with the numbers (also printed in the .md):
  * params and GFLOPs @256x256 are properties of the network, so every tiling variant of a model has the same values; what tiling changes
    is the work per image, visible only in s/image. `est_gflops_per_image` (derived, not in any metrics.json) = gflops_256 * processed pixels / 256^2
    with processed pixels = 1280*720 (full-frame) or windows * tile^2; it ignores boundary / attention-matrix details.
  * s/image = mean time of the image loop (read, pad, forward, blend, write PNG; model loading excluded) on the shared laptop RTX 4060 (8 GB);
    runs were made on different days and with different precisions (see `precision`): read it to a factor of ~1.3, not to the second digit.
    E03 has no `s_per_image`; its value is `inference_wall_s_per_image` (whole process, including start-up), marked in `note`.
  * P3 small models are trained 20k iterations only (see docs/11): they are NOT comparable to the pretrained 300k-iteration models in accuracy.
  * NAFNet + TLC on 112 images is E07d (fp32), the only 112-image TLC run with its own metrics.json.
"""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from p4_common import (BTL, FIG, GRID, H, INK, INK2, MUTED, RES, SURF, W, C_AQUA, C_BLUE, C_ORANGE, C_VIOLET,  # noqa: E402
                       RUNS, check_runs, metrics, tile_windows)

E07B = json.load(open(os.path.join(BTL, 'runs/E07b_model_complexity/2026-11-30_08-12-01/metrics.json')))
CX = {'Restormer': (E07B['restormer_params_M'], E07B['restormer_gflops_256']),
      'MPRNet': (E07B['mprnet_params_M'], E07B['mprnet_gflops_256']),
      'NAFNet': (E07B['nafnet_params_M'], E07B['nafnet_gflops_256'])}

# subset, family, label, inference ('full' | 'tile720' | 'tile384'), run key, complexity key (family or a P3 full-frame run key)
ROWS = [
    ('1111', 'Restormer', 'Restormer', 'full', 'R_full', 'Restormer'),
    ('1111', 'Restormer', 'Restormer', 'tile720', 'R_t720', 'Restormer'),
    ('1111', 'Restormer', 'Restormer', 'tile384', 'R_t384', 'Restormer'),
    ('1111', 'MPRNet', 'MPRNet', 'full', 'MPR', 'MPRNet'),
    ('1111', 'NAFNet', 'NAFNet + TLC', 'full', 'NAF', 'NAFNet'),
    ('112', 'Restormer', 'Restormer', 'full', 'R_full112', 'Restormer'),
    ('112', 'Restormer', 'Restormer', 'tile720', 'R_t720_112', 'Restormer'),
    ('112', 'Restormer', 'Restormer', 'tile384', 'R_t384_112', 'Restormer'),
    ('112', 'MPRNet', 'MPRNet', 'full', 'MPR_full112', 'MPRNet'),
    ('112', 'MPRNet', 'MPRNet', 'tile720', 'MPR_t720', 'MPRNet'),
    ('112', 'MPRNet', 'MPRNet', 'tile384', 'MPR_t384', 'MPRNet'),
    ('112', 'NAFNet', 'NAFNet no TLC', 'full', 'NAF_noTLC', 'NAFNet'),
    ('112', 'NAFNet', 'NAFNet no TLC', 'tile720', 'NAF_noTLC_t720', 'NAFNet'),
    ('112', 'NAFNet', 'NAFNet no TLC', 'tile384', 'NAF_noTLC_t384', 'NAFNet'),
    ('112', 'NAFNet', 'NAFNet + TLC', 'full', 'NAF_TLC_fp32', 'NAFNet'),
    ('112', 'small', 'small E11 seed 100', 'full', 'S_E11a', 'S_E11a'),
    ('112', 'small', 'small E11 seed 200', 'full', 'S_E11b', 'S_E11a'),
    ('112', 'small', 'small E12 (+FFT loss)', 'full', 'S_E12', 'S_E11a'),
    ('112', 'small', 'small E13 (plain FFN)', 'full', 'S_E13', 'S_E13'),
    ('112', 'small', 'small E14 (no dwconv)', 'full', 'S_E14', 'S_E14'),
    ('112', 'small', 'small E11 seed 100', 'tile384', 'S_E11a_t384', 'S_E11a'),
    ('112', 'small', 'small E11 seed 200', 'tile384', 'S_E11b_t384', 'S_E11a'),
    ('112', 'small', 'small E12 (+FFT loss)', 'tile384', 'S_E12_t384', 'S_E11a'),
    ('112', 'small', 'small E13 (plain FFN)', 'tile384', 'S_E13_t384', 'S_E13'),
    ('112', 'small', 'small E14 (no dwconv)', 'tile384', 'S_E14_t384', 'S_E14'),
]
COLOR = {'Restormer': C_BLUE, 'MPRNet': C_ORANGE, 'NAFNet': C_VIOLET, 'small': C_AQUA}
MARK = {'full': 'o', 'tile720': 's', 'tile384': 'D'}


def n_windows(tile):
    return len(tile_windows(tile, 64, W)) * len(tile_windows(tile, 64, H))


def build():
    out = []
    for subset, fam, label, inf, key, cx in ROWS:
        m = metrics(key)
        assert m['n_images'] == int(subset), (key, m['n_images'])
        if cx in CX:
            params, gf = CX[cx]
        else:
            c = metrics(cx)
            params, gf = c['params_M'], c['gflops_256']
        note = ''
        if 's_per_image' in m:
            spi = m['s_per_image']
        else:
            spi = m['inference_wall_s_per_image']
            note = 's/image = inference_wall_s_per_image (whole process, includes start-up)'
        px = H * W if inf == 'full' else n_windows(int(inf[4:])) * int(inf[4:]) ** 2
        exp, att, _, _ = RUNS[key]
        out.append(dict(subset=subset, family=fam, model=label, inference=inf, precision=m.get('precision', 'fp32'), n_images=m['n_images'],
                        psnr=round(m['psnr'], 3), ssim_basicsr=round(m['ssim_basicsr'], 4), params_M=params, gflops_256=gf,
                        s_per_image=round(spi, 3), est_gflops_per_image=round(gf * px / 256 ** 2, 0), source=f'{exp}/{att}', note=note))
    return out


def write(rows):
    keys = list(rows[0])
    with open(os.path.join(RES, 'P4_accuracy_complexity.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)
    lines = []
    for subset, title in [('1111', 'Whole GoPro test set (1111 images)'), ('112', '112-image subset of E05 (all models; PSNR is ~0.1 dB lower than on 1111 for the same model)')]:
        lines += [f'### {title}', '', '| Model | Inference | Precision | PSNR (dB) | SSIM (b) | Params (M) | GFLOPs @256² | est. GFLOPs/image | s/image |',
                  '|---|---|---|---|---|---|---|---|---|']
        for r in rows:
            if r['subset'] == subset:
                lines.append(f"| {r['model']} | {r['inference']} | {r['precision']} | {r['psnr']:.3f} | {r['ssim_basicsr']:.4f} | {r['params_M']:.2f} | "
                             f"{r['gflops_256']:.2f} | {r['est_gflops_per_image']:.0f} | {r['s_per_image']:.2f} |")
        lines.append('')
    lines += ['Tile variants: overlap 64 (`tile720` = 2 windows, `tile384` = 12 windows per 1280x720 image); `full` = one forward pass on the whole image.',
              'Params and GFLOPs @256x256 come from E07b / P3 `metrics.json`; est. GFLOPs/image is derived (gflops_256 x processed pixels / 256²).',
              'Time is the image loop on a shared laptop GPU, runs on different days and precisions: indicative only. Small models: 20k iterations of training only.', '']
    open(os.path.join(RES, 'P4_accuracy_complexity.md'), 'w').write('\n'.join(lines))
    print('\n'.join(lines))


def style(ax):
    ax.set_facecolor(SURF)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=8)


def figure(rows):
    """3 x 3: row 1 = 1111 images; rows 2-3 = the 112-image subset, pretrained models (row 2) and small P3 models (row 3, other y range)."""
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    fig, axs = plt.subplots(3, 3, figsize=(13, 10.2), facecolor=SURF)
    xcols = [('params_M', 'parameters (M, log)'), ('gflops_256', 'GFLOPs @ 256x256 (log)'), ('s_per_image', 'seconds / image (log, shared GPU)')]
    ticks_big = [[20, 30, 40, 70], [50, 100, 200, 500, 800], [0.5, 1, 2, 4]]     # x ticks of rows 1-2
    ticks_small = [[3.2, 3.5, 3.8], [17, 19, 21.65], [0.3, 0.5, 1]]              # x ticks of row 3
    short = {('Restormer', 'full'): 'R full', ('Restormer', 'tile720'): 'R tile 720', ('Restormer', 'tile384'): 'R tile 384', ('MPRNet', 'full'): 'MPRNet',
             ('NAFNet', 'full'): 'NAFNet + TLC'}
    panels = [('1111', lambda r: True, '1111 images'), ('112', lambda r: r['family'] != 'small', '112 images\npretrained models'),
              ('112', lambda r: r['family'] == 'small', '112 images, small P3 models\n(own y range!)')]
    for i, (subset, sel, ttl) in enumerate(panels):
        rs = [r for r in rows if r['subset'] == subset and sel(r)]
        for j, (xk, xl) in enumerate(xcols):
            ticks = (ticks_small if i == 2 else ticks_big)[j]
            ax = axs[i, j]
            style(ax)
            for r in rs:
                mk = '*' if 'TLC' in r['model'] and 'no TLC' not in r['model'] else MARK[r['inference']]
                ax.plot(r[xk], r['psnr'], mk, color=COLOR[r['family']], ms=12 if mk == '*' else 8, mec=SURF, mew=1.0, ls='none')
                if subset == '1111':
                    ax.annotate(short[(r['family'], r['inference'])], (r[xk], r['psnr']), textcoords='offset points', xytext=(7, -3), fontsize=7.5, color=INK2)
            ax.set_xscale('log')
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
            lo, hi = min(r[xk] for r in rs), max(r[xk] for r in rs)
            ax.set_xlim(lo / 1.2, hi * 1.9 if subset == '1111' else hi * 1.2)
            ax.set_xlabel(xl, fontsize=8.5, color=INK2)
            if j == 0:
                ax.set_ylabel(f'PSNR (dB)\n{ttl}', fontsize=9, color=INK)
    fam = [Line2D([], [], marker='o', color=c, ls='none', ms=7, label=n) for n, c in
           [('Restormer (pretrained)', C_BLUE), ('MPRNet', C_ORANGE), ('NAFNet', C_VIOLET), ('small Restormer (P3, 20k iter)', C_AQUA)]]
    mode = [Line2D([], [], marker=m, color=INK2, ls='none', ms=6 if m != '*' else 9, label=n) for n, m in
            [('full-frame', 'o'), ('tile 720/64', 's'), ('tile 384/64', 'D'), ('full-frame + TLC (112: fp32)', '*')]]
    fig.legend(handles=fam + mode, fontsize=8, frameon=False, loc='lower center', ncol=4)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    p = os.path.join(FIG, 'P4_accuracy_complexity.png')
    fig.savefig(p, dpi=105, facecolor=SURF)
    plt.close(fig)
    print('wrote', p, os.path.getsize(p) // 1024, 'KiB')


if __name__ == '__main__':
    check_runs()
    rows = build()
    write(rows)
    figure(rows)
