"""P2 summary: E08 / E08b (tiling without overlap), E09 (tile 384/64 on all 1111 images), E10 (tiling for the baselines).

Reads the valid attempts of results/experiments.csv (the latest valid attempt per configuration) and writes
    results/P2_E08_overlap.csv       one row per (tile, window layout): PSNR/SSIM, windows, share of averaged pixels, delta vs full-frame
    results/P2_E09_tile384_full.csv  mean PSNR/SSIM of E09, E04, E03, E07 on 1111 / 999 (not used to pick tile 384) / 112 images
    results/P2_E10_baselines.csv     one row per (model, setting) on the 112-image subset, with delta vs full-frame + 95% CI
    results/P2_paired_tests.csv      every paired per-image PSNR test (d = A - B), with 95% CI, sign counts, t / Wilcoxon p
    results/P2_summary.md            the headline tables (paste into docs/10_tile_ablation.md)
    results/P2_E08_overlap.png, results/P2_E10_baselines.png
and prints the consistency checks. Missing experiments are skipped (so it can run on partial data). Usage (env `restormer`):
    python scripts/summarize_p2.py

Window layouts (1280 x 720 image, Restormer's tiling code): "shift" = last window moved back to the border (E03-E05, E08);
"partial" = last window clipped (E08b; with overlap 0 the windows are strictly disjoint, nothing is averaged).
`layout_stats` mirrors the layout functions of scripts/test_motion_deblur_tiled.py and is cross-checked against the window
counts / coverage that the runs recorded.
"""
import csv
import json
import os
import sys

import numpy as np

BTL = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(BTL, 'scripts'))
from paired_psnr import paired_stats, read_col  # noqa: E402
from summarize_e05 import load_runs as load_e05, valid_attempts  # noqa: E402

RES = os.path.join(BTL, 'results')
SUBSET = [l.strip() for l in open(os.path.join(BTL, 'runs/E05_gopro_tile_sweep/subset_files.txt')) if l.strip()]
H, W = 720, 1280


class Run:
    """One valid attempt: metrics.json + per-image PSNR / SSIM(b) dicts."""

    def __init__(self, exp, attempt, d, m=None):
        self.exp, self.attempt, self.dir = exp, attempt, d
        self.m = m if m is not None else json.load(open(os.path.join(d, 'metrics.json')))
        self.p = read_col(os.path.join(d, 'per_image.csv'), 'psnr')
        self.s = read_col(os.path.join(d, 'per_image.csv'), 'ssim_basicsr')

    def mean(self, names, col='p'):
        return float(np.mean([getattr(self, col)[n] for n in names]))


def last_valid(exp, pred=lambda m: True):
    """Latest valid attempt of `exp` whose metrics satisfy pred, as a Run (None if there is none)."""
    best = None
    for a in sorted(valid_attempts(exp), key=lambda r: r['attempt']):
        d = os.path.join(BTL, a['run_dir'])
        if os.path.exists(os.path.join(d, 'metrics.json')) and os.path.exists(os.path.join(d, 'per_image.csv')):
            m = json.load(open(os.path.join(d, 'metrics.json')))
            if pred(m):
                best = Run(exp, a['attempt'], d, m)
    return best


def windows_1d(length, tile, stride, last):
    if length <= tile:
        return [(0, length)]
    if last == 'shift':
        return [(p, tile) for p in list(range(0, length - tile, stride)) + [length - tile]]
    st = [0]
    while st[-1] + tile < length:
        st.append(st[-1] + stride)
    return [(p, min(tile, length - p)) for p in st]


def layout_stats(tile, overlap, last):
    """(windows, mean coverage, share of pixels covered by >= 2 windows, y-starts, x-starts) for a 1280 x 720 image."""
    wins = [windows_1d(L, tile, tile - overlap, last) for L in (H, W)]
    cnt = []
    for win, L in zip(wins, (H, W)):
        c = np.zeros(L)
        for p, size in win:
            c[p:p + size] += 1
        cnt.append(c)
    return (len(wins[0]) * len(wins[1]), float(cnt[0].mean() * cnt[1].mean()), float(1 - (cnt[0] == 1).mean() * (cnt[1] == 1).mean()),
            [p for p, _ in wins[0]], [p for p, _ in wins[1]])


PAIRED = []  # rows of results/P2_paired_tests.csv


def add_pair(family, tag, A, B, names, la, lb, per_image=None):
    """Paired test d = A - B over `names`; A, B are Runs (or {name: value} dicts via per_image=(a_dict, b_dict))."""
    a, b = per_image if per_image else (A.p, B.p)
    s = paired_stats(a, b, list(names))
    s.update(family=family, comparison=tag, A=la, B=lb)
    PAIRED.append(s)
    return s


def fmt(s, digits=3):
    return f"{s['mean_diff']:+.{digits}f} [{s['ci95_lo']:+.{digits}f}, {s['ci95_hi']:+.{digits}f}]"


def write_csv(path, rows, cols):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([f'{r[c]:.6g}' if isinstance(r.get(c), float) else r.get(c, '') for c in cols])
    print('wrote', path)


def png_dir(run):
    """Folder with the output PNGs of a Restormer attempt (runs/<EXP>/<attempt> -> Restormer/Motion_Deblurring/results/<EXP>/<attempt>/GoPro)."""
    return os.path.join(BTL, 'Restormer', 'Motion_Deblurring', 'results', run.exp, run.attempt, 'GoPro')


def seam_profile(tile, full, disjoint, overlapped, bands=((0, 8), (8, 16), (16, 32), (32, 64), (64, 1e9))):
    """Pooled PSNR (dB) of three Restormer runs in bands of distance (px) to the nearest internal seam of the DISJOINT layout.

    Pixels next to a seam of a disjoint tiling see a truncated context (reflect padding) -> the band 'far from seams' isolates the
    effect of the window size itself, the bands near seams show the damage that overlap + averaging repairs.
    Pooled = 10 log10(255^2 / mean squared error over all pixels, channels and images of the band)."""
    import cv2
    _, _, _, ys, xs = layout_stats(tile, 0, 'partial')
    d = []
    for L, st in ((H, ys[1:]), (W, xs[1:])):   # distance of each row / column to the nearest internal seam line
        d.append(np.min(np.abs(np.arange(L)[:, None] + 0.5 - np.array(st)[None, :]), axis=1) if st else np.full(L, 1e9))
    dist = np.minimum(d[0][:, None], d[1][None, :])
    masks = [(dist >= lo) & (dist < hi) for lo, hi in bands]
    runs = {'full': full, 'disjoint': disjoint, 'overlapped': overlapped}
    sse = {k: np.zeros(len(bands)) for k in runs}
    gt_dir = os.path.join(BTL, 'Restormer', 'Motion_Deblurring', 'Datasets', 'test', 'GoPro', 'target')
    for stem in SUBSET:
        gt = cv2.imread(os.path.join(gt_dir, stem + '.png')).astype(np.float64)
        for k, run in runs.items():
            err = ((cv2.imread(os.path.join(png_dir(run), stem + '.png')).astype(np.float64) - gt) ** 2).sum(2)
            for b, m in enumerate(masks):
                sse[k][b] += err[m].sum()
    rows = []
    for b, (lo, hi) in enumerate(bands):
        n = masks[b].sum() * 3 * len(SUBSET)
        ps = {k: 10 * np.log10(255 ** 2 / (sse[k][b] / n)) for k in runs}
        rows.append(dict(tile=tile, band_px=f'{lo}-{int(hi)}' if hi < 1e9 else f'>={lo}', pixel_share=float(masks[b].mean()),
                         psnr_full=ps['full'], psnr_disjoint=ps['disjoint'], psnr_overlapped=ps['overlapped'],
                         gain_disjoint_vs_full=ps['disjoint'] - ps['full'], gain_overlapped_vs_full=ps['overlapped'] - ps['full'],
                         gain_overlapped_vs_disjoint=ps['overlapped'] - ps['disjoint']))
    return rows


# palette tokens (reference palette, light surface; first three slots validate all-pairs): blue, orange, aqua
SURF, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'


def style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                         'text.color': INK, 'axes.facecolor': SURF, 'figure.facecolor': SURF, 'savefig.facecolor': SURF})
    return plt


def dodge_plot(ax, groups, series, ylabel, ylim=None):
    """Dot + 95% CI per (group, series). series: [(name, color, marker, {group: stats dict})]; stats has mean_diff, ci95_lo, ci95_hi."""
    k = len(series)
    off = (np.arange(k) - (k - 1) / 2) * 0.22
    ax.axhline(0, color=INK2, lw=1.0, zorder=1)
    for j, (name, col, mk, data) in enumerate(series):
        xs = [i + off[j] for i, g in enumerate(groups) if g in data]
        ys = [data[g]['mean_diff'] for g in groups if g in data]
        lo = [data[g]['mean_diff'] - data[g]['ci95_lo'] for g in groups if g in data]
        hi = [data[g]['ci95_hi'] - data[g]['mean_diff'] for g in groups if g in data]
        ax.errorbar(xs, ys, yerr=[lo, hi], color=col, lw=0, elinewidth=2, capsize=3, zorder=2)
        ax.plot(xs, ys, color=col, lw=1.2, alpha=0.5, zorder=2)
        ax.plot(xs, ys, color=col, lw=0, marker=mk, ms=8, mec=SURF, mew=1.5, label=name, zorder=3)
        for g, x, y in zip([g for g in groups if g in data], xs, ys):  # value labels in ink (aqua is below 3:1 on the light surface)
            if any(g in d2 and abs(d2[g]['mean_diff'] - y) < 1e-9 for _, _, _, d2 in series[:j]):
                continue  # identical to an earlier series at this x (same windows): label it once
            ax.annotate(f'{y:+.2f}', (x, y), textcoords='offset points', xytext=(7, 0), ha='left', va='center', fontsize=8, color=INK2,
                        bbox=dict(boxstyle='round,pad=0.12', fc=SURF, ec='none', alpha=0.9), zorder=4)
    ax.set_xticks(range(len(groups)), groups)
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylabel(ylabel)
    ax.grid(axis='y', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    if ylim:
        ax.set_ylim(*ylim)


def main():
    md = []
    e05, _ = load_e05()
    assert ('full', 0, 0, 'fp16') in e05, 'E05 full-frame fp16 attempt missing'
    # E05 runs as Run objects (load_e05 returns dicts with PSNR only; Run also reads SSIM)
    E05 = {k: Run('E05_gopro_tile_sweep', r['attempt'], r['dir'], r['m']) for k, r in e05.items()}
    FULL = E05[('full', 0, 0, 'fp16')]
    cons = []  # consistency checks (text lines)

    # ------------------------------------------------------------------ E08 / E08b
    TILES = [256, 384, 512, 720]
    variants = []  # (tile, experiment tag, layout label, Run or None, nominal overlap, last_window)
    for t in TILES:
        ov05 = 32 if t == 256 else 64   # E05 used overlap 32 for tile 256 and 64 for the others
        variants.append((t, 'E05', f'overlap {ov05}, shift', E05.get(('tiled', t, ov05, 'fp32')), ov05, 'shift'))
        variants.append((t, 'E08', 'overlap 0, shift', last_valid('E08_gopro_tile_nooverlap', lambda m, t=t: m.get('tile') == t and m.get('precision') == 'fp32'), 0, 'shift'))
        variants.append((t, 'E08b', 'overlap 0, partial (disjoint)', last_valid('E08b_gopro_tile_disjoint', lambda m, t=t: m.get('tile') == t and m.get('precision') == 'fp32'), 0, 'partial'))
    R = {(t, tag): run for t, tag, _, run, _, _ in variants if run is not None}
    rows = []
    for t, tag, lab, run, ov, last in variants:
        if run is None:
            continue
        nw, cov, multi, ys, xs = layout_stats(t, ov, last)
        got = run.m.get('windows_per_image')
        assert not got or list(got) == [nw], (t, tag, got, nw)             # mirror == what the run recorded
        if 'mean_coverage' in run.m:
            assert abs(run.m['mean_coverage'] - cov) < 1e-3 and abs(run.m['frac_px_multi_covered'] - multi) < 1e-3  # recorded rounded to 4 decimals
        s = paired_stats(run.p, FULL.p, SUBSET)
        rows.append(dict(tile=t, experiment=tag, layout=lab, windows=nw, mean_coverage=cov, share_px_averaged=multi,
                         y_starts='/'.join(map(str, ys)), x_starts='/'.join(map(str, xs)), n_images=run.m['n_images'],
                         psnr=run.m['psnr'], ssim_basicsr=run.m['ssim_basicsr'], delta_vs_full_fp16=s['mean_diff'],
                         ci95_lo=s['ci95_lo'], ci95_hi=s['ci95_hi'], frac_images_better=s['frac_a_better'],
                         s_per_image=run.m['s_per_image'], attempt=run.attempt))
    if rows:
        write_csv(os.path.join(RES, 'P2_E08_overlap.csv'), rows, list(rows[0]))
        md.append('### E08 / E08b: Restormer tile sweep without overlap (112 images, fp32; full-frame fp16 = %.3f dB)\n' % FULL.m['psnr'])
        md.append('| Tile | Layout | Windows | Pixels averaged | Mean coverage | PSNR (dB) | SSIM (b) | Delta vs full-frame [95% CI] | s/img |\n|---|---|---|---|---|---|---|---|---|')
        for r in rows:
            md.append(f"| {r['tile']} | {r['experiment']}: {r['layout']} | {r['windows']} | {100 * r['share_px_averaged']:.1f}% | {r['mean_coverage']:.2f}x | "
                      f"{r['psnr']:.3f} | {r['ssim_basicsr']:.4f} | {r['delta_vs_full_fp16']:+.3f} [{r['ci95_lo']:+.3f}, {r['ci95_hi']:+.3f}] | {r['s_per_image']:.2f} |")
        md.append('')
    # paired comparisons per tile size
    dec = []
    for t in TILES:
        a05, a08, a08b = R.get((t, 'E05')), R.get((t, 'E08')), R.get((t, 'E08b'))
        if a08 is not None:
            add_pair('E08', f'tile {t}: E08 overlap 0 (shift) vs E05', a08, a05, SUBSET, f'E08 {t}/0 shift', f'E05 {t}/{32 if t == 256 else 64}')
            add_pair('E08', f'tile {t}: E08 overlap 0 (shift) vs full-frame fp16', a08, FULL, SUBSET, f'E08 {t}/0 shift', 'full-frame fp16')
        if a08b is not None:
            s_win = add_pair('E08b', f'tile {t}: disjoint windows vs full-frame fp16 (window-size effect)', a08b, FULL, SUBSET, f'E08b {t}/0 partial', 'full-frame fp16')
            s_avg = add_pair('E08b', f'tile {t}: E05 overlapped vs disjoint (averaging effect)', a05, a08b, SUBSET, f'E05 {t}', f'E08b {t}/0 partial')
            s_tot = add_pair('E08b', f'tile {t}: E05 overlapped vs full-frame fp16 (total)', a05, FULL, SUBSET, f'E05 {t}', 'full-frame fp16')
            dec.append((t, s_tot, s_win, s_avg))
        if a08 is not None and a08b is not None:
            add_pair('E08b', f'tile {t}: E08 (shift, ov 0) vs disjoint', a08, a08b, SUBSET, f'E08 {t}/0 shift', f'E08b {t}/0 partial')
    if (720, 'E08') in R and (720, 'E05') in R:  # same windows -> must be bit-identical (determinism check)
        d = max(abs(R[(720, 'E08')].p[n] - R[(720, 'E05')].p[n]) for n in SUBSET)
        cons.append(f'E08 tile 720/0 vs E05 tile 720/64 (identical windows: y = 0, x = 0 / 560): max |dPSNR| = {d:.6f} dB')
    if dec:
        md.append('### Decomposition of the tiling gain (paired, d in dB, 95% CI)\n')
        md.append('| Tile | Total: E05 overlapped - full-frame | Window size: disjoint - full-frame | Averaging: E05 - disjoint | Share of gain from window size |\n|---|---|---|---|---|')
        for t, st, sw, sa in dec:
            md.append(f"| {t} | {fmt(st)} | {fmt(sw)} | {fmt(sa)} | {100 * sw['mean_diff'] / st['mean_diff']:.0f}% |")
        md.append('')

    seam = []
    for t in TILES:
        if all((t, k) in R for k in ('E05', 'E08b')):
            seam += seam_profile(t, FULL, R[(t, 'E08b')], R[(t, 'E05')])
    if seam:
        write_csv(os.path.join(RES, 'P2_E08b_seam_profile.csv'), seam, list(seam[0]))
        md.append('### E08b: pooled PSNR gain over full-frame by distance to the nearest seam of the disjoint tiling (dB)\n')
        md.append('| Tile | Distance to seam (px) | Pixels | Disjoint - full-frame | Overlapped (E05) - full-frame | Overlapped - disjoint |\n|---|---|---|---|---|---|')
        for r in seam:
            md.append(f"| {r['tile']} | {r['band_px']} | {100 * r['pixel_share']:.1f}% | {r['gain_disjoint_vs_full']:+.3f} | {r['gain_overlapped_vs_full']:+.3f} | {r['gain_overlapped_vs_disjoint']:+.3f} |")
        md.append('')

    # ------------------------------------------------------------------ E09
    E04 = last_valid('E04_gopro_eval_fullframe_fp16')
    E03 = last_valid('E03_gopro_eval_pretrained')
    E07 = last_valid('E07_gopro_eval_nafnet')
    E09 = last_valid('E09_gopro_tile384_full')
    if E09 is not None and E04 is not None:
        allnames = sorted(E09.p)
        assert len(allnames) == 1111 and set(allnames) == set(E04.p), 'E09 does not cover the 1111 images'
        rest = [n for n in allnames if n not in set(SUBSET)]
        sets = [('1111 (all)', allnames), ('999 (not used to choose tile 384)', rest), ('112 (E05 subset, used to choose it)', SUBSET)]
        cfgs = [('E09 Restormer tile 384/64, fp32', E09), ('E04 Restormer full-frame, fp16', E04), ('E03 Restormer tile 720/64, fp32', E03),
                ('E07 NAFNet + TLC, full-frame, fp16', E07)]
        rows9 = []
        for lab, run in cfgs:
            if run is not None:
                rows9.append(dict(config=lab, exp=run.exp, attempt=run.attempt, **{f'psnr_{k.split()[0]}': run.mean(v) for k, v in sets},
                                  **{f'ssim_basicsr_{k.split()[0]}': run.mean(v, 's') for k, v in sets}))
        write_csv(os.path.join(RES, 'P2_E09_tile384_full.csv'), rows9, list(rows9[0]))
        md.append('### E09: Restormer tile 384/64 on all test images (mean PSNR dB / SSIM (b))\n')
        md.append('| Config | 1111 images | 999 images (held out from the choice of 384) | 112 images (E05 subset) |\n|---|---|---|---|')
        for r in rows9:
            md.append(f"| {r['config']} | **{r['psnr_1111']:.3f}** / {r['ssim_basicsr_1111']:.4f} | {r['psnr_999']:.3f} / {r['ssim_basicsr_999']:.4f} | {r['psnr_112']:.3f} / {r['ssim_basicsr_112']:.4f} |")
        md.append('')
        md.append('| Paired d = A - B | Images | mean d (dB) [95% CI] | median | A better | t-test p | Wilcoxon p | d_z |\n|---|---|---|---|---|---|---|---|')
        for la, A, lb, B in (('E09', E09, 'E04 full-frame fp16', E04), ('E09', E09, 'E03 tile 720/64', E03), ('E07 NAFNet+TLC', E07, 'E09', E09)):
            if A is None or B is None:
                continue
            for sl, names in sets:
                s = add_pair('E09', f'{la} vs {lb} on {sl}', A, B, names, la, lb)
                md.append(f"| {la} - {lb} | {sl} | {fmt(s)} | {s['median_diff']:+.3f} | {s['n_a_better']}/{s['n']} ({100 * s['frac_a_better']:.1f}%) | "
                          f"{s['p_ttest']:.2g} | {s['p_wilcoxon']:.2g} | {s['cohen_dz']:.2f} |")
        md.append('')
        # per-sequence breakdown of E09 - E04 (sequence = stem before '-')
        seq = {}
        for n in allnames:
            seq.setdefault(n.split('-')[0], []).append(E09.p[n] - E04.p[n])
        seqm = {k: float(np.mean(v)) for k, v in seq.items()}
        md.append(f"Per sequence (E09 - E04, mean dB): {sum(v > 0 for v in seqm.values())}/{len(seqm)} sequences positive; "
                  f"min {min(seqm.values()):+.3f} ({min(seqm, key=seqm.get)}), max {max(seqm.values()):+.3f} ({max(seqm, key=seqm.get)}).\n")
        t384 = E05.get(('tiled', 384, 64, 'fp32'))
        if t384 is not None:
            d = max(abs(E09.p[n] - t384.p[n]) for n in SUBSET)
            cons.append(f'E09 restricted to the 112-image subset vs E05 tile 384/64 fp32 (same config): max |dPSNR| = {d:.6f} dB')
        if E03 is not None:
            d = np.mean([E09.p[n] - E03.p[n] for n in allnames])
            cons.append(f'E09 - E03 on 1111 images: {d:+.4f} dB (E03 = tile 720/64 fp32, E04 = full-frame fp16)')
        write_csv(os.path.join(RES, 'P2_E09_per_sequence.csv'),
                  [dict(sequence=k, n=len(v), mean_gain_vs_E04=float(np.mean(v)), min_gain=float(np.min(v)), max_gain=float(np.max(v))) for k, v in sorted(seq.items())],
                  ['sequence', 'n', 'mean_gain_vs_E04', 'min_gain', 'max_gain'])

    # ------------------------------------------------------------------ E10
    N_FULL = last_valid('E07c_gopro_eval_nafnet_noTLC_subset112')
    N_TLC = last_valid('E07_gopro_eval_nafnet')
    E06 = last_valid('E06_gopro_eval_mprnet')

    def e10(model, tile):
        return last_valid('E10_baselines_tile_subset112', lambda m: m.get('model') == model and m.get('tile') == tile and not m.get('tlc'))

    M = {'Restormer': {0: FULL, 384: E05.get(('tiled', 384, 64, 'fp32')), 720: E05.get(('tiled', 720, 64, 'fp32'))},
         'NAFNet (no TLC)': {0: N_FULL, 384: e10('nafnet', 384), 720: e10('nafnet', 720)},
         'MPRNet': {0: e10('mprnet', 0), 384: e10('mprnet', 384), 720: e10('mprnet', 720)}}
    rows10, gains = [], {}
    for model, d in M.items():
        base = d[0]
        for tile, run in d.items():
            if run is None or base is None:
                continue
            s = paired_stats(run.p, base.p, SUBSET)
            gains[(model, tile)] = s
            proto = ('fp16' if tile == 0 else 'fp32') if model == 'Restormer' else 'fp16'   # Restormer tiles are the fp32 runs of E05
            rows10.append(dict(model=model, setting='full-frame' if tile == 0 else f'tile {tile}/64', precision=proto, exp=run.exp, attempt=run.attempt,
                               n_images=run.m['n_images'], psnr=run.mean(SUBSET), ssim_basicsr=run.mean(SUBSET, 's'), delta_vs_full=s['mean_diff'],
                               ci95_lo=s['ci95_lo'], ci95_hi=s['ci95_hi'], frac_images_better=s['frac_a_better'], p_ttest=s['p_ttest'],
                               p_wilcoxon=s['p_wilcoxon'], s_per_image=run.m.get('s_per_image', float('nan')),
                               peak_vram_torch_allocated_mib=run.m.get('peak_vram_torch_allocated_mib', float('nan'))))
            if tile:
                add_pair('E10', f'{model}: tile {tile}/64 vs full-frame', run, base, SUBSET, f'{model} tile {tile}/64', f'{model} full-frame')
    if rows10:
        write_csv(os.path.join(RES, 'P2_E10_baselines.csv'), rows10, list(rows10[0]))
        md.append('### E10: tiling for the baselines (112 images; full-frame fp16 reference of each model)\n')
        md.append('| Model | Setting | Precision | PSNR (dB) | SSIM (b) | Delta vs full-frame [95% CI] | Images better | t-test p | s/img |\n|---|---|---|---|---|---|---|---|---|')
        for r in rows10:
            dl = '' if r['setting'] == 'full-frame' else f"{r['delta_vs_full']:+.3f} [{r['ci95_lo']:+.3f}, {r['ci95_hi']:+.3f}]"
            ib = '' if r['setting'] == 'full-frame' else f"{round(r['frac_images_better'] * r['n_images'])}/{r['n_images']}"
            pt = '' if r['setting'] == 'full-frame' else f"{r['p_ttest']:.2g}"
            md.append(f"| {r['model']} | {r['setting']} | {r['precision']} | {r['psnr']:.3f} | {r['ssim_basicsr']:.4f} | {dl} | {ib} | {pt} | {r['s_per_image']:.2f} |")
        md.append('')
        # difference of the gains (Restormer - baseline) per image
        md.append('| Gain of Restormer minus gain of the baseline (paired over images) | mean [95% CI] | Restormer gain larger on |\n|---|---|---|')
        for other in ('NAFNet (no TLC)', 'MPRNet'):
            for tile in (384, 720):
                R_, R0, O_, O0 = M['Restormer'][tile], M['Restormer'][0], M[other][tile], M[other][0]
                if None in (R_, R0, O_, O0):
                    continue
                gr = {n: R_.p[n] - R0.p[n] for n in SUBSET}
                go = {n: O_.p[n] - O0.p[n] for n in SUBSET}
                s = add_pair('E10', f'gain(Restormer tile {tile}/64) - gain({other} tile {tile}/64)', None, None, SUBSET, f'Restormer gain @ {tile}', f'{other} gain @ {tile}', per_image=(gr, go))
                md.append(f"| tile {tile}/64: Restormer - {other} | {fmt(s)} | {s['n_a_better']}/{s['n']} |")
        md.append('')
        if M['NAFNet (no TLC)'][384] is not None and N_TLC is not None:
            s = add_pair('E10', 'NAFNet noTLC tile 384/64 vs NAFNet + TLC full-frame', M['NAFNet (no TLC)'][384], N_TLC, SUBSET, 'NAFNet noTLC tile 384/64', 'NAFNet TLC full-frame')
            md.append(f"NAFNet without TLC at tile 384/64 minus NAFNet + TLC full-frame (E07 on the 112 images): {fmt(s)} dB.\n")
            if N_FULL is not None:
                s = add_pair('E10', 'NAFNet TLC full-frame vs noTLC full-frame (TLC gain)', N_TLC, N_FULL, SUBSET, 'NAFNet TLC full-frame', 'NAFNet noTLC full-frame')
        if E06 is not None and M['MPRNet'][0] is not None:
            d = max(abs(E06.p[n] - M['MPRNet'][0].p[n]) for n in SUBSET)
            cons.append(f'E10 MPRNet full-frame (subset run) vs E06 (1111-image run) on the subset: max |dPSNR| = {d:.6f} dB')

        plt = style()
        fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150, constrained_layout=True)
        groups = ['tile 384 / overlap 64', 'tile 720 / overlap 64']
        look = (('Restormer', 'Restormer (fp32 tiles vs fp16 full-frame)', BLUE, 'o'), ('NAFNet (no TLC)', 'NAFNet, no TLC (fp16)', ORANGE, 's'),
                ('MPRNet', 'MPRNet (fp16)', AQUA, '^'))
        series = [(lab, col, mk, {g: gains[(m, t)] for g, t in zip(groups, (384, 720)) if (m, t) in gains}) for m, lab, col, mk in look]
        dodge_plot(ax, groups, series, 'PSNR gain over the same model full-frame (dB)')
        ax.legend(loc='upper right', frameon=False, fontsize=9)
        ax.set_title('E10: gain of tiling over full-frame, GoPro test subset (n = 112, paired, 95% CI)', loc='left', fontsize=11, color=INK)
        fig.savefig(os.path.join(RES, 'P2_E10_baselines.png'), dpi=150, bbox_inches='tight')
        plt.close(fig)
        print('wrote', os.path.join(RES, 'P2_E10_baselines.png'))

    # ------------------------------------------------------------------ E08 figure
    if dec:
        plt = style()
        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=150, constrained_layout=True, gridspec_kw={'width_ratios': [1.25, 1]})
        groups = [str(t) for t in TILES]

        def gain_of(tag):
            return {str(t): paired_stats(R[(t, tag)].p, FULL.p, SUBSET) for t in TILES if (t, tag) in R}
        series = [('E05: overlap 64 (256: 32), averaged', BLUE, 'o', gain_of('E05')),
                  ('E08: overlap 0, last window shifted back', AQUA, '^', gain_of('E08')),
                  ('E08b: disjoint windows (nothing averaged)', ORANGE, 's', gain_of('E08b'))]
        dodge_plot(ax, groups, [s for s in series if s[3]], 'PSNR gain over full-frame fp16 (dB)')
        ax.set_xlabel('tile size (px)')
        ax.legend(loc='upper right', frameon=False, fontsize=9)
        ax.set_title('Gain over full-frame, per image paired (n = 112, 95% CI)', loc='left', fontsize=11, color=INK)
        # right: gain vs distance to the nearest seam of the disjoint layout (tile 384), pooled PSNR over the 112 images
        sp = [r for r in seam if r['tile'] == 384]
        if sp:
            xb = range(len(sp))
            ax2.axhline(0, color=INK2, lw=1.0, zorder=1)
            for key, lab, col, mk in (('gain_overlapped_vs_full', 'E05 tile 384/64 (overlapped)', BLUE, 'o'),
                                      ('gain_disjoint_vs_full', 'E08b tile 384/0 (disjoint)', ORANGE, 's')):
                ax2.plot(xb, [r[key] for r in sp], color=col, lw=2, marker=mk, ms=8, mec=SURF, mew=1.5, label=lab, zorder=3)
                for x, r in zip(xb, sp):  # label above the higher of the two series at this x, below the lower one
                    other = r['gain_disjoint_vs_full' if key == 'gain_overlapped_vs_full' else 'gain_overlapped_vs_full']
                    ax2.annotate(f'{r[key]:+.2f}', (x, r[key]), textcoords='offset points', xytext=(0, 9 if r[key] >= other else -16),
                                 ha='center', fontsize=8, color=INK2)
            ax2.set_ylim(-1.7, 1.0)
            ax2.set_xlim(-0.4, len(sp) - 0.6)
            ax2.set_xticks(list(xb), [f"{r['band_px']}\n{100 * r['pixel_share']:.0f}% px" for r in sp])
            ax2.set_xlabel('distance to the nearest internal tile seam (px) and share of pixels')
            ax2.set_ylabel('pooled PSNR gain over full-frame (dB)')
            ax2.grid(axis='y', color=GRID, lw=0.8)
            ax2.set_axisbelow(True)
            for sp_ in ('top', 'right'):
                ax2.spines[sp_].set_visible(False)
            ax2.legend(loc='lower right', frameon=False, fontsize=9)
            ax2.set_title('Tile 384: where the gain comes from', loc='left', fontsize=11, color=INK)
        fig.suptitle('E08: Restormer tiling with and without overlap, GoPro test subset', x=0.01, ha='left', fontsize=11, color=INK)
        fig.savefig(os.path.join(RES, 'P2_E08_overlap.png'), dpi=150, bbox_inches='tight')
        plt.close(fig)
        print('wrote', os.path.join(RES, 'P2_E08_overlap.png'))

    # ------------------------------------------------------------------ outputs
    if PAIRED:
        cols = ['family', 'comparison', 'A', 'B', 'n', 'mean_diff', 'std_diff', 'sem', 'ci95_lo', 'ci95_hi', 'median_diff', 'frac_a_better',
                'n_a_better', 'n_a_worse', 'n_equal', 'p_ttest', 'p_wilcoxon', 'cohen_dz']
        write_csv(os.path.join(RES, 'P2_paired_tests.csv'), PAIRED, cols)
    md.append('Consistency checks:\n\n' + '\n'.join(f'- {c}' for c in cons) + '\n')
    open(os.path.join(RES, 'P2_summary.md'), 'w').write('\n'.join(md))
    print('wrote', os.path.join(RES, 'P2_summary.md'))
    print('\n'.join(md))
    for s in PAIRED:
        print(f"[{s['family']}] {s['comparison']}: {fmt(s, 4)} dB, A better {s['n_a_better']}/{s['n']}, p_t={s['p_ttest']:.2g}, p_w={s['p_wilcoxon']:.2g}")


if __name__ == '__main__':
    main()
