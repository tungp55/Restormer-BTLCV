"""Summarise E05 (tile-size / precision sweep on the every-10th-image GoPro subset).

Reads every VALID attempt (valid == yes in results/experiments.csv) of E05_gopro_tile_sweep, and writes
    results/E05_tile_sweep.csv   one row per setting (latest valid attempt per (mode, tile, overlap, precision))
    results/E05_tile_sweep.png   left: PSNR vs tile size (+ full-frame as separate point/line); right: s/image
    results/E05_paired_tests.csv paired per-image PSNR differences (see below)
and prints the paired tests + consistency checks. Usage (env `restormer` active; needs numpy/scipy/matplotlib):
    python scripts/summarize_e05.py

Paired tests (per-image PSNR differences on the same subset; d = A - B):
  * every tiled fp32 setting vs full-frame fp16 (the headline one is the best tiled fp32 setting)
  * tile 720 fp16 vs full-frame fp16   (same precision: isolates the effect of tiling)
  * tile 720 fp32 vs tile 720 fp16     (same tiling: isolates the effect of precision)
Consistency checks (if E03/E04 have valid attempts): E05 tile 720/64 fp32 vs E03 and E05 full-frame fp16 vs E04, restricted
to the subset, should agree to ~0.
"""
import csv
import json
import os
import sys

import numpy as np

BTL = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(BTL, 'scripts'))
from paired_psnr import paired_stats, read_col  # noqa: E402

EXP = 'E05_gopro_tile_sweep'
OUT_CSV = os.path.join(BTL, 'results', 'E05_tile_sweep.csv')
OUT_PNG = os.path.join(BTL, 'results', 'E05_tile_sweep.png')
OUT_PAIRED = os.path.join(BTL, 'results', 'E05_paired_tests.csv')
REQUIRED = ['tile', 'overlap', 'precision', 'psnr', 'ssim_basicsr', 'ssim_skimage', 'input_psnr', 's_per_image',
            'peak_vram_torch_allocated_mib', 'peak_vram_nvidia_smi_mib']


def valid_attempts(exp_id):
    rows = list(csv.DictReader(open(os.path.join(BTL, 'results', 'experiments.csv'))))
    return [r for r in rows if r['exp_id'] == exp_id and r['valid'] == 'yes']


def load_runs():
    subset = [l.strip() for l in open(os.path.join(BTL, 'runs', EXP, 'subset_files.txt')) if l.strip()]
    runs = {}
    for r in sorted(valid_attempts(EXP), key=lambda r: r['attempt']):
        d = os.path.join(BTL, r['run_dir'])
        m = json.load(open(os.path.join(d, 'metrics.json')))
        miss = [k for k in REQUIRED if k not in m]
        if miss:
            print(f"!! skip {r['attempt']}: metrics.json lacks {miss}")
            continue
        pi = read_col(os.path.join(d, 'per_image.csv'))
        if sorted(pi) != sorted(subset):
            print(f"!! skip {r['attempt']}: per_image.csv does not match subset_files.txt ({len(pi)} vs {len(subset)})")
            continue
        full = m.get('mode') == 'fullframe'
        key = ('full', 0, 0, m['precision']) if full else ('tiled', m['tile'], m['overlap'], m['precision'])
        if key in runs:
            print(f"!! {key}: several valid attempts, keeping the latest ({r['attempt']}, previous {runs[key]['attempt']})")
        runs[key] = dict(key=key, attempt=r['attempt'], full=full, m=m, per_image=pi, dir=d)
    return runs, subset


def label(run):
    k = run['key']
    return f'full-frame {k[3]}' if run['full'] else f'tile {k[1]} / ov {k[2]} {k[3]}'


def write_csv(runs, ref):
    cols = ['setting', 'mode', 'tile', 'overlap', 'precision', 'n_images', 'psnr', 'psnr_std', 'ssim_basicsr', 'ssim_skimage',
            'input_psnr', 'psnr_gain', 'delta_psnr_vs_fullframe_fp16', 's_per_image', 'forward_s_per_image',
            'windows_per_image', 'peak_vram_torch_allocated_mib', 'peak_vram_torch_reserved_mib', 'peak_vram_nvidia_smi_mib',
            'attempt']
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(cols)
        for run in runs:
            m = run['m']
            w.writerow([label(run), 'fullframe' if run['full'] else 'tiled', m['tile'], m['overlap'], m['precision'],
                        m['n_images'], f"{m['psnr']:.4f}", f"{m['psnr_std']:.4f}", f"{m['ssim_basicsr']:.5f}",
                        f"{m['ssim_skimage']:.5f}", f"{m['input_psnr']:.4f}", f"{m['psnr'] - m['input_psnr']:.4f}",
                        f"{m['psnr'] - ref['m']['psnr']:.4f}" if ref else '', f"{m['s_per_image']:.3f}",
                        f"{m.get('forward_s_per_image', float('nan')):.3f}",
                        '/'.join(str(x) for x in m.get('windows_per_image', [])),
                        f"{m['peak_vram_torch_allocated_mib']:.0f}", f"{m.get('peak_vram_torch_reserved_mib', float('nan')):.0f}",
                        m['peak_vram_nvidia_smi_mib'], run['attempt']])
    print('wrote', OUT_CSV)


def plot(runs, ref):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # tokens (reference palette, light surface): slot 1 blue = fp32, slot 2 orange = fp16
    SURF, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
    BLUE, ORANGE = '#2a78d6', '#eb6834'
    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                         'ytick.color': INK2, 'text.color': INK, 'axes.facecolor': SURF, 'figure.facecolor': SURF,
                         'savefig.facecolor': SURF})
    tiled = [r for r in runs if not r['full']]
    fulls = [r for r in runs if r['full']]
    tiles = sorted({r['key'][1] for r in tiled})
    pos = {t: i for i, t in enumerate(tiles)}
    x_full = len(tiles) - 0.5 + 0.9
    ov = {t: next(r['key'][2] for r in tiled if r['key'][1] == t) for t in tiles}
    xticks = [pos[t] for t in tiles] + ([x_full] if fulls else [])
    nwin = lambda r: '/'.join(str(x) for x in r['m'].get('windows_per_image', [])) or '?'
    win = {t: nwin(next(r for r in tiled if r['key'][1] == t)) for t in tiles}
    xlabels = [f'{t}\nov {ov[t]}\n{win[t]} windows' for t in tiles] + ([f'full-frame\n1280x720\n1 window'] if fulls else [])

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=150, constrained_layout=True)
    panels = [(axes[0], 'psnr', 'PSNR (dB), mean over images', 'PSNR vs tile size', '{:.2f}'),
              (axes[1], 's_per_image', 'seconds per image', 'Time per image vs tile size', '{:.2f}')]
    for ax, key, ylab, title, fmt in panels:
        fp32 = sorted([r for r in tiled if r['key'][3] == 'fp32'], key=lambda r: r['key'][1])
        fp16 = sorted([r for r in runs if r['key'][3] == 'fp16'], key=lambda r: (r['full'], r['key'][1]))
        # fp16 markers sit 0.13 to the right of their x so that tile 720 fp32 / fp16 do not hide each other
        xp = lambda r: x_full if r['full'] else pos[r['key'][1]] + (0.13 if r['key'][3] == 'fp16' else 0)
        if ref is not None:  # full-frame fp16 as a faint reference line across the tile area
            ax.axhline(ref['m'][key], color=ORANGE, lw=1.0, ls=(0, (4, 3)), alpha=0.55, zorder=1,
                       label='full-frame fp16 (reference line)' if key == 'psnr' else None)
        ax.axvline((len(tiles) - 1 + x_full) / 2, color=GRID, lw=1.0, zorder=0)
        if fp32:
            ax.plot([xp(r) for r in fp32], [r['m'][key] for r in fp32], color=BLUE, lw=2, marker='o', ms=8,
                    mec=SURF, mew=1.5, label='tiled, fp32', zorder=3)
        if fp16:
            ax.plot([xp(r) for r in fp16], [r['m'][key] for r in fp16], color=ORANGE, lw=0, marker='s', ms=8,
                    mec=SURF, mew=1.5, label='fp16 autocast (tile 720, full-frame)', zorder=3)
        for r in fp32 + fp16:
            dx, dy, txt = 0, 9, fmt.format(r['m'][key])
            twin = next((q for q in fp32 + fp16 if q is not r and not q['full'] and not r['full']
                         and q['key'][1] == r['key'][1]), None)
            if twin is not None and key == 'psnr' and abs(twin['m'][key] - r['m'][key]) < 0.005:
                # tile 720: fp32 and fp16 coincide -> one shared label (on the fp32 marker), none on the fp16 one
                if r['key'][3] == 'fp16':
                    continue
                dx, dy, txt = 8, -30, txt + '\n(fp32 = fp16)'
            elif r['key'][3] == 'fp16' and not r['full']:
                dx, dy = 14, -15
            ax.annotate(txt, (xp(r), r['m'][key]), textcoords='offset points', xytext=(dx, dy), ha='center',
                        fontsize=9, color=INK2)
        ax.set_xticks(xticks, xlabels)
        ax.set_xlim(-0.6, x_full + 0.6)
        ax.set_ylabel(ylab)
        ax.set_title(title, loc='left', fontsize=11, color=INK)
        ax.grid(axis='y', color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        if key == 's_per_image':
            ax.set_ylim(0, max(r['m'][key] for r in runs) * 1.2)
        else:
            vals = [r['m'][key] for r in runs]
            pad = max(0.05, (max(vals) - min(vals)) * 0.25)
            ax.set_ylim(min(vals) - pad, max(vals) + pad)
    axes[0].legend(loc='upper right', frameon=False, fontsize=9)
    n = runs[0]['m']['n_images']
    fig.suptitle(f'E05: Restormer (motion_deblurring.pth) on a GoPro test subset, every 10th image (n = {n}, identical for all settings)',
                 x=0.01, ha='left', fontsize=11, color=INK)
    fig.text(0.01, -0.055, 'Overlap (ov) in px; windows = tiles per 1280x720 image (the last window is shifted back to the image border). '
             's/image = read + pad + forward + blend + PNG write on RTX 4060 Laptop (8 GB), model loading excluded.',
             fontsize=8, color=INK2, ha='left')
    fig.savefig(OUT_PNG, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('wrote', OUT_PNG)


def paired_report(runs_by_key, ref):
    rows = []

    def add(tag, a, b):
        s = paired_stats(a['per_image'], b['per_image'])
        s.update(comparison=tag, A=label(a), B=label(b), attempt_A=a['attempt'], attempt_B=b['attempt'])
        rows.append(s)
        return s

    tiled32 = sorted([r for r in runs_by_key.values() if not r['full'] and r['key'][3] == 'fp32'], key=lambda r: r['key'][1])
    best = max(tiled32, key=lambda r: r['m']['psnr']) if tiled32 else None
    if ref is not None:
        for r in tiled32:
            add('best tiled fp32 vs full-frame fp16' if r is best else 'tiled fp32 vs full-frame fp16', r, ref)
        r720h = runs_by_key.get(('tiled', 720, 64, 'fp16'))
        if r720h:
            add('tile 720 fp16 vs full-frame fp16 (same precision)', r720h, ref)
    r720 = runs_by_key.get(('tiled', 720, 64, 'fp32'))
    r720h = runs_by_key.get(('tiled', 720, 64, 'fp16'))
    if r720 and r720h:
        add('tile 720 fp32 vs tile 720 fp16 (same tiling)', r720, r720h)
    if best is not None and r720 is not None and best is not r720:
        add('best tiled fp32 vs tile 720 fp32', best, r720)
    for lo, hi in zip(tiled32, tiled32[1:]):
        add('adjacent tile sizes, fp32 (smaller tile vs larger tile)', lo, hi)
    cols = ['comparison', 'A', 'B', 'n', 'mean_diff', 'std_diff', 'sem', 'ci95_lo', 'ci95_hi', 'median_diff', 'frac_a_better',
            'n_a_better', 'n_a_worse', 'n_equal', 'p_ttest', 'p_wilcoxon', 'cohen_dz', 'attempt_A', 'attempt_B']
    with open(OUT_PAIRED, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(cols)
        for s in rows:
            w.writerow([s[c] if not isinstance(s[c], float) else f'{s[c]:.6g}' for c in cols])
    print('wrote', OUT_PAIRED)
    print('\n== paired per-image PSNR differences d = A - B (dB), subset n =', rows[0]['n'] if rows else '?')
    for s in rows:
        print(f"[{s['comparison']}]\n  A = {s['A']}   B = {s['B']}\n  mean d = {s['mean_diff']:+.4f} dB (std {s['std_diff']:.4f}, "
              f"95% CI [{s['ci95_lo']:+.4f}, {s['ci95_hi']:+.4f}]), median {s['median_diff']:+.4f}; A better on "
              f"{s['n_a_better']}/{s['n']} = {100 * s['frac_a_better']:.1f}% (worse {s['n_a_worse']}, equal {s['n_equal']}); "
              f"paired t p = {s['p_ttest']:.3g}, Wilcoxon p = {s['p_wilcoxon']:.3g}, d_z = {s['cohen_dz']:.2f}")
    return best


def consistency(runs_by_key, subset):
    print('\n== consistency checks (per-image PSNR on the subset)')
    for key, exp in ((('tiled', 720, 64, 'fp32'), 'E03_gopro_eval_pretrained'), (('full', 0, 0, 'fp16'), 'E04_gopro_eval_fullframe_fp16')):
        run = runs_by_key.get(key)
        att = [a for a in valid_attempts(exp) if a['status'] == 'ok']
        if run is None or not att:
            print(f'  {exp}: nothing to compare'); continue
        for a in att:
            other = read_col(os.path.join(BTL, a['run_dir'], 'per_image.csv'))
            if not set(subset) <= set(other):
                continue
            d = np.array([run['per_image'][n] - other[n] for n in subset])
            print(f"  E05 {label(run)} vs {exp}/{a['attempt']}: max |dPSNR| = {np.abs(d).max():.6f} dB, mean = {d.mean():+.6f}")


def main():
    runs_by_key, subset = load_runs()
    if not runs_by_key:
        sys.exit('no valid E05 attempts with complete metrics found')
    order = sorted(runs_by_key.values(), key=lambda r: (r['full'], r['key'][1], r['key'][3]))
    ref = runs_by_key.get(('full', 0, 0, 'fp16'))
    print(f'{len(order)} settings, subset of {len(subset)} images')
    write_csv(order, ref)
    print(f"\n{'setting':<28} {'PSNR':>8} {'SSIM_b':>8} {'SSIM_sk':>8} {'s/img':>7} {'fwd s':>7} {'VRAM alloc MiB':>15} {'nvsmi MiB':>10}")
    for r in order:
        m = r['m']
        print(f"{label(r):<28} {m['psnr']:8.3f} {m['ssim_basicsr']:8.4f} {m['ssim_skimage']:8.4f} {m['s_per_image']:7.2f} "
              f"{m.get('forward_s_per_image', float('nan')):7.2f} {m['peak_vram_torch_allocated_mib']:15.0f} {m['peak_vram_nvidia_smi_mib']:10d}")
    plot(order, ref)
    paired_report(runs_by_key, ref)
    consistency(runs_by_key, subset)


if __name__ == '__main__':
    main()
