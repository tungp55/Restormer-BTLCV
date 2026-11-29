"""Paired per-image PSNR comparison of two evaluation runs (reusable; also imported by summarize_e05.py).

For images present in both per_image.csv files (matched by name): d = psnr_A - psnr_B, then
mean, std, standard error, 95% CI (t), fraction of images where A is better, paired t-test and Wilcoxon signed-rank.

Usage:
    python scripts/paired_psnr.py A/per_image.csv B/per_image.csv [--subset subset_files.txt] [--col psnr]
e.g. E04 (full-frame fp16) vs E03 (tiled 720 fp32) on all 1111 images:
    python scripts/paired_psnr.py runs/E04_gopro_eval_fullframe_fp16/<attempt>/per_image.csv \
        runs/E03_gopro_eval_pretrained/2026-11-29_17-43-43/per_image.csv
"""
import argparse
import csv
import json

import numpy as np
from scipy import stats


def read_col(path, col='psnr'):
    with open(path) as f:
        return {r['name']: float(r[col]) for r in csv.DictReader(f)}


def paired_stats(a, b, names=None):
    """a, b: {name: value}. Returns dict for d = a - b over `names` (default: names common to both)."""
    if names is None:
        names = sorted(set(a) & set(b))
    missing = [n for n in names if n not in a or n not in b]
    assert not missing, f'{len(missing)} names missing in a or b: {missing[:3]}'
    d = np.array([a[n] - b[n] for n in names], dtype=np.float64)
    n = len(d)
    sd = float(d.std(ddof=1))
    sem = sd / np.sqrt(n)
    tcrit = stats.t.ppf(0.975, n - 1)
    t = stats.ttest_rel([a[k] for k in names], [b[k] for k in names])
    nz = d[d != 0]
    w_p = float(stats.wilcoxon(d).pvalue) if len(nz) > 0 else float('nan')
    return {'n': n, 'mean_diff': float(d.mean()), 'std_diff': sd, 'sem': float(sem),
            'ci95_lo': float(d.mean() - tcrit * sem), 'ci95_hi': float(d.mean() + tcrit * sem),
            'median_diff': float(np.median(d)),
            'frac_a_better': float((d > 0).mean()), 'n_a_better': int((d > 0).sum()),
            'n_a_worse': int((d < 0).sum()), 'n_equal': int((d == 0).sum()),
            't_stat': float(t.statistic), 'p_ttest': float(t.pvalue), 'p_wilcoxon': w_p,
            'cohen_dz': float(d.mean() / sd) if sd > 0 else float('nan')}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('a')
    ap.add_argument('b')
    ap.add_argument('--col', default='psnr')
    ap.add_argument('--subset', default=None, help='text file with image stems; restrict to them')
    args = ap.parse_args()
    a, b = read_col(args.a, args.col), read_col(args.b, args.col)
    names = None
    if args.subset:
        names = [l.strip() for l in open(args.subset) if l.strip()]
    else:
        assert set(a) == set(b), f'image sets differ ({len(a)} vs {len(b)}); pass --subset to restrict'
    r = paired_stats(a, b, names)
    print(json.dumps(r, indent=2))


if __name__ == '__main__':
    main()
