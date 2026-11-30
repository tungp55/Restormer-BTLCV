"""P3 summary: small-Restormer training ablations E11 (baseline, 2 seeds), E12 (L1+FFT), E13 (plain FFN), E14 (MDTA without dwconv).

Reads the VALID attempts of results/experiments.csv whose metrics.json has a `name` (the config name, written by scripts/p3_train_eval.sh)
and writes
    results/P3_ablation.csv         one row per run: PSNR / SSIM, params, GFLOPs, final loss, deltas vs E11 (see below)
    results/P3_ablation.md          the headline table as markdown (paste into docs/11_training_ablation.md)
    results/P3_paired_tests.csv     paired per-image PSNR tests (d = A - B) of every variant vs E11 seed 100 and vs seed 200
    results/P3_ablation.png         training loss, validation PSNR, deltas vs E11 with seed-spread error bars
    results/P3_tile384_supplement.{csv,md}   (if E11c_p3_eval_tile384 exists) the same checkpoints evaluated with tile 384 / overlap 64 / fp32
Usage (env `restormer`): python scripts/summarize_p3.py [--prefix smoke_]   (--prefix only to test the script on smoke-test runs)

Noise floor. E11 is trained with two seeds a, b (PSNR on the 112-image subset). The seed spread is |a - b|; with n = 2 the sample
std is s = |a - b| / sqrt(2) (ONE degree of freedom: a rough number, not a confidence interval). A variant is a single run (seed 100,
the same seed as E11a, so it also has the same data order and, where its parameters are unchanged, the same initialisation).
  delta_vs_mean = PSNR(variant) - mean(a, b);  its 1-sigma noise is s * sqrt(1 + 1/2)  (one run minus the mean of two runs).
  "above seed noise" = |delta_vs_mean| > 2 * s * sqrt(1.5)  (a deliberately modest bar for n = 2; see the docs for the discussion).
The paired per-image 95% CI (scripts/paired_psnr.py) only describes image-to-image variation of the test subset, NOT seed variation.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

BTL = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(BTL, 'scripts'))
from paired_psnr import paired_stats, read_col  # noqa: E402

RES = os.path.join(BTL, 'results')
# key, label, config name, colour (reference palette order blue, orange, violet, aqua: validated on the light surface, see docs)
RUNS = [('E11a', 'E11 seed 100', 'E11_small_L1_seed100'), ('E11b', 'E11 seed 200', 'E11_small_L1_seed200'),
        ('E12', 'E12 L1 + 0.1 FFT', 'E12_small_L1_fft'), ('E13', 'E13 plain FFN', 'E13_small_plainFFN'),
        ('E14', 'E14 MDTA no dwconv', 'E14_small_noDWattn')]
SURF, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
SHORT = {'E11a': 'E11\nseed 100', 'E11b': 'E11\nseed 200', 'E12': 'E12\n+ FFT loss', 'E13': 'E13\nplain FFN', 'E14': 'E14\nno dwconv'}
COL = {'E11a': '#2a78d6', 'E11b': '#2a78d6', 'E12': '#eb6834', 'E13': '#6250d6', 'E14': '#1baf7a'}


def load(prefix):
    rows = list(csv.DictReader(open(os.path.join(RES, 'experiments.csv'))))
    best = {}
    for r in sorted(rows, key=lambda r: r['attempt']):
        if r['valid'] != 'yes':
            continue
        d = os.path.join(BTL, r['run_dir'])
        mp = os.path.join(d, 'metrics.json')
        if not os.path.exists(mp):
            continue
        m = json.load(open(mp))
        if 'name' in m and 'train_iters' in m:
            best[m['name']] = dict(attempt=r['attempt'], dir=d, m=m, exp=r['exp_id'], dur=float(r['duration_s']))
    out = {}
    for key, label, name in RUNS:
        r = best.get(prefix + name)
        if r is None:
            print(f'-- {label}: no valid attempt yet')
            continue
        r.update(key=key, label=label, per_image=read_col(os.path.join(r['dir'], 'per_image.csv'), 'psnr'),
                 ssim_img=read_col(os.path.join(r['dir'], 'per_image.csv'), 'ssim_basicsr'))
        cv = list(csv.DictReader(open(os.path.join(r['dir'], 'loss_curve.csv'))))
        r['curve'] = {c: np.array([float(x[c]) if x.get(c, '') != '' else np.nan for x in cv])
                      for c in ('iter', 'l_pix', 'val_psnr', 'l1', 'fft_over_l1')}
        out[key] = r
    return out


def smooth(y, k=10):
    """Moving average over k samples (= 1000 iterations: the log has one single-batch loss every 100 iterations)."""
    y = np.asarray(y, float)
    ok = ~np.isnan(y)
    out = np.full_like(y, np.nan)
    idx = np.flatnonzero(ok)
    v = y[idx]
    c = np.cumsum(np.insert(v, 0, 0))
    for j in range(len(v)):
        lo = max(0, j - k + 1)
        out[idx[j]] = (c[j + 1] - c[lo]) / (j + 1 - lo)
    return out


def tile_supplement(R, noise):
    """Supplementary protocol: E11c_p3_eval_tile384 (same checkpoints, tile 384/64 fp32, same 112 images). Writes csv + md, returns rows."""
    rows = list(csv.DictReader(open(os.path.join(RES, 'experiments.csv'))))
    best = {}
    for r in sorted(rows, key=lambda r: r['attempt']):
        if r['exp_id'] != 'E11c_p3_eval_tile384' or r['valid'] != 'yes':
            continue
        d = os.path.join(BTL, r['run_dir'])
        m = json.load(open(os.path.join(d, 'metrics.json')))
        name = os.path.basename(os.path.dirname(os.path.dirname(m['weights'])))  # .../experiments/<name>/models/net_g_latest.pth
        best[name] = dict(m=m, per_image=read_col(os.path.join(d, 'per_image.csv'), 'psnr'), attempt=r['attempt'])
    out = {k: best[R[k]['m']['name']] for k in R if R[k]['m']['name'] in best}
    if not out:
        return []
    pt = {k: v['m']['psnr'] for k, v in out.items()}
    gap = abs(pt['E11a'] - pt['E11b']) if 'E11a' in pt and 'E11b' in pt else None
    ref = (pt['E11a'] + pt['E11b']) / 2 if gap is not None else pt.get('E11a')
    sig = gap / np.sqrt(2) * np.sqrt(1.5) if gap is not None else None
    tab = []
    for k, v in out.items():
        row = dict(key=k, run=R[k]['label'], psnr_tile384=pt[k], ssim_basicsr_tile384=v['m']['ssim_basicsr'], psnr_fullframe=R[k]['m']['psnr'],
                   tile_minus_fullframe=pt[k] - R[k]['m']['psnr'], delta_vs_E11mean_tile384=pt[k] - ref if ref is not None else '',
                   delta_vs_E11mean_fullframe=R[k]['m']['psnr'] - (noise['mean'] if noise else R['E11a']['m']['psnr']), attempt=v['attempt'])
        if 'E11a' in out and k != 'E11a':
            st = paired_stats(v['per_image'], out['E11a']['per_image'])
            row.update(delta_vs_E11_seed100_tile384=st['mean_diff'], paired_ci_lo=st['ci95_lo'], paired_ci_hi=st['ci95_hi'])
        if gap is not None:
            row['E11_seed_gap_tile384'] = gap
        tab.append(row)
    cols = []
    for row in tab:
        cols += [c for c in row if c not in cols]
    with open(os.path.join(RES, 'P3_tile384_supplement.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(tab)
    md = ['| Run | PSNR tile 384/64 (dB) | SSIM | PSNR full-frame (dB, main table) | tile - full-frame | Δ vs E11 mean, tile (dB) | Δ vs E11 mean, full-frame (dB) |', '|---|---|---|---|---|---|---|']
    for r in tab:
        md.append(f"| {r['run']} | {r['psnr_tile384']:.3f} | {r['ssim_basicsr_tile384']:.4f} | {r['psnr_fullframe']:.3f} | {r['tile_minus_fullframe']:+.3f} | "
                  f"{r['delta_vs_E11mean_tile384']:+.3f} | {r['delta_vs_E11mean_fullframe']:+.3f} |")
    if gap is not None:
        md += ['', f"E11 seed gap under tile 384/64: {gap:.3f} dB (full-frame: {noise['gap']:.3f} dB); 1-sigma of a single-run delta: {sig:.3f} dB."]
    open(os.path.join(RES, 'P3_tile384_supplement.md'), 'w').write('\n'.join(md) + '\n')
    print('\nSupplement (tile 384/64 fp32):\n' + '\n'.join(md))
    return tab


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--prefix', default='', help='config-name prefix (smoke_ to test on the smoke runs)')
    a = ap.parse_args()
    R = load(a.prefix)
    assert R, 'no valid P3 attempts'
    p = {k: R[k]['m']['psnr'] for k in R}

    # ---- noise floor ----
    noise = None
    if 'E11a' in R and 'E11b' in R:
        gap = abs(p['E11a'] - p['E11b'])
        s = gap / np.sqrt(2)
        noise = dict(gap=gap, s=s, sigma_delta=s * np.sqrt(1.5), mean=(p['E11a'] + p['E11b']) / 2)
        sd_ssim = abs(R['E11a']['m']['ssim_basicsr'] - R['E11b']['m']['ssim_basicsr'])
        print(f"E11 seeds: {p['E11a']:.4f} / {p['E11b']:.4f}  gap {gap:.4f} dB  s {s:.4f}  (SSIM gap {sd_ssim:.5f})")
    base = R.get('E11a')
    ref_mean = noise['mean'] if noise else (p['E11a'] if 'E11a' in p else None)

    # ---- paired tests + table ----
    tests, table = [], []
    for k, r in R.items():
        m = r['m']
        row = dict(key=k, run=r['label'], name=m['name'], seed=int(json.load(open(os.path.join(r['dir'], 'meta.json')))['seed'] or 0),
                   psnr=m['psnr'], ssim_basicsr=m['ssim_basicsr'], ssim_skimage=m['ssim_skimage'], params_M=m['params_M'],
                   gflops_256=m['gflops_256'], train_iters=m['train_iters'], l_pix_last1000=m['l_pix_last1000'],
                   l1_last1000=m.get('l1_last1000', m['l_pix_last1000']), val_psnr_last=m['val_psnr_last'],
                   s_per_iter=m['s_per_iter_median'], train_time_h=(m.get('train_time_s_last_segment') or 0) / 3600,
                   n_resumes=m['n_resumes'], attempt=r['attempt'])
        if base is not None:
            row['params_pct_vs_E11'] = 100 * (m['params_M'] / base['m']['params_M'] - 1)
            row['gflops_pct_vs_E11'] = 100 * (m['gflops_256'] / base['m']['gflops_256'] - 1)
        if ref_mean is not None:
            row['delta_vs_E11mean'] = m['psnr'] - ref_mean
        if base is not None and k != 'E11a':
            row['delta_vs_E11_seed100'] = m['psnr'] - p['E11a']
            st = paired_stats(r['per_image'], base['per_image'])
            row.update(paired_ci_lo=st['ci95_lo'], paired_ci_hi=st['ci95_hi'], frac_images_better=st['frac_a_better'])
            tests.append(dict(A=r['label'], B='E11 seed 100', **st))
            if 'E11b' in R and k != 'E11b':
                tests.append(dict(A=r['label'], B='E11 seed 200', **paired_stats(r['per_image'], R['E11b']['per_image'])))
        if noise and k not in ('E11a', 'E11b'):
            row['seed_sigma_delta'] = noise['sigma_delta']
            row['above_seed_noise'] = abs(row['delta_vs_E11mean']) > 2 * noise['sigma_delta']
            row['delta_over_seed_gap'] = row['delta_vs_E11mean'] / noise['gap'] if noise['gap'] > 0 else float('nan')
        table.append(row)
    cols = []
    for row in table:
        cols += [c for c in row if c not in cols]
    with open(os.path.join(RES, 'P3_ablation.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(table)
    if tests:
        tc = list(tests[0])
        with open(os.path.join(RES, 'P3_paired_tests.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=tc)
            w.writeheader()
            w.writerows(tests)

    # ---- markdown ----
    md = ['| Run | PSNR (dB) | SSIM | Params (M) | GFLOPs@256 | Δ vs E11 mean (dB) | Δ vs E11 seed 100, paired 95% CI (dB) | above seed noise? |',
          '|---|---|---|---|---|---|---|---|']
    for r in table:
        d = f"{r['delta_vs_E11mean']:+.3f}" if 'delta_vs_E11mean' in r else ''
        c = f"{r['delta_vs_E11_seed100']:+.3f} [{r['paired_ci_lo']:+.3f}, {r['paired_ci_hi']:+.3f}]" if 'paired_ci_lo' in r else ''
        ab = {True: 'yes', False: 'no'}.get(r.get('above_seed_noise'), '')
        pp = f"{r['params_M']:.3f}" + (f" ({r['params_pct_vs_E11']:+.1f}%)" if abs(r.get('params_pct_vs_E11', 0)) > 0.05 else '')
        md.append(f"| {r['run']} | {r['psnr']:.3f} | {r['ssim_basicsr']:.4f} | {pp} | {r['gflops_256']:.2f} | {d} | {c} | {ab} |")
    if noise:
        md += ['', f"E11 seed spread: |a - b| = {noise['gap']:.3f} dB (s = {noise['s']:.3f} dB, 1 degree of freedom); 1-sigma noise of a single-run delta vs the 2-seed mean: "
                   f"{noise['sigma_delta']:.3f} dB; 'above seed noise' = |delta| > {2 * noise['sigma_delta']:.3f} dB."]
    open(os.path.join(RES, 'P3_ablation.md'), 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))

    tile_supplement(R, noise)

    # ---- figure ----
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                         'text.color': INK, 'axes.facecolor': SURF, 'figure.facecolor': SURF, 'savefig.facecolor': SURF})
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8), dpi=150, constrained_layout=True, gridspec_kw={'width_ratios': [1.15, 1.0, 1.0]})
    ax = axs[0]  # training loss (L1 term), smoothed
    for k, r in R.items():
        c = r['curve']
        y = c['l1'] if k == 'E12' else c['l_pix']  # E12: l_pix is L1 + 0.1 FFT; compare the L1 part
        it = np.array(c['iter'])
        ok = ~np.isnan(y)
        ax.plot(it[ok], smooth(np.array(y)[ok]), color=COL[k], lw=2.0 if k != 'E11b' else 1.6, ls='--' if k == 'E11b' else '-', label=r['label'])
    ax.set_yscale('log')
    ax.set_xlabel('iteration')
    ax.set_ylabel('training L1 (batch loss, 1000-iteration moving average)')
    ax.set_title('Training L1 loss (E12: its L1 term only)', loc='left', fontsize=10.5)
    ax.grid(color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=8.5)

    ax = axs[1]  # validation PSNR
    for k, r in R.items():
        c = r['curve']
        it, v = np.array(c['iter']), np.array(c['val_psnr'])
        ok = ~np.isnan(v)
        ax.plot(it[ok], v[ok], color=COL[k], lw=2.0 if k != 'E11b' else 1.6, ls='--' if k == 'E11b' else '-', marker='o', ms=4, mec=SURF)
    ax.set_xlabel('iteration')
    ax.set_ylabel('PSNR (dB), 100 crops 256 x 256 of GoPro test')
    ax.set_title('Validation PSNR during training (monitoring only)', loc='left', fontsize=10.5)
    ax.grid(color=GRID, lw=0.8)

    ax = axs[2]  # deltas vs E11 mean with seed-noise error bars
    ax.axhline(0, color=INK2, lw=1.0)
    if noise:
        ax.axhspan(-noise['gap'] / 2, noise['gap'] / 2, color='#2a78d6', alpha=0.12, lw=0, label='E11 two-seed range')
    labels = []
    for i, k in enumerate(['E11a', 'E11b', 'E12', 'E13', 'E14']):
        if k not in R:
            continue
        d = p[k] - ref_mean
        err = noise['sigma_delta'] if (noise and k not in ('E11a', 'E11b')) else 0
        ax.errorbar([i], [d], yerr=[err] if err else None, color=COL[k], lw=0, elinewidth=2.2, capsize=4, zorder=2)
        ax.plot([i], [d], marker='o' if k != 'E11b' else 's', ms=9, color=COL[k], mec=SURF, mew=1.5, zorder=3)
        ax.annotate(f'{d:+.2f}', (i, d), textcoords='offset points', xytext=(12, -3), fontsize=9, color=INK)
        labels.append((i, SHORT[k]))
    ax.set_xlim(-0.6, 4.9)
    ax.set_xticks([i for i, _ in labels])
    ax.set_xticklabels([l for _, l in labels], fontsize=8.5)
    ax.set_ylabel('PSNR - mean of the two E11 seeds (dB)')
    ax.set_title('Effect of each change vs the noise floor', loc='left', fontsize=10.5)
    ax.grid(axis='y', color=GRID, lw=0.8)
    if noise:
        ax.set_xlabel(f"band: the two E11 seeds ({noise['gap']:.2f} dB apart)\nbars: ±1 sigma of one run vs the 2-seed mean ({noise['sigma_delta']:.2f} dB, from 1 d.o.f.)",
                      fontsize=8.5)
    fig.savefig(os.path.join(RES, 'P3_ablation.png'))
    plt.close(fig)
    print('wrote results/P3_ablation.{csv,md,png}, P3_paired_tests.csv')


if __name__ == '__main__':
    main()
