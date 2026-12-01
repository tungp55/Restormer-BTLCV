"""P5 summary: Gaussian colour denoising, Restormer vs DRUNet -> results/P5_denoising.{csv,md}, P5_paired_tests.csv, P5_precision_check.csv.

Reads results/experiments.csv: for every experiment the LAST attempt with valid=yes.
  E16  Restormer blind (one model)            E16b Restormer non-blind (one model per sigma)       E16c Restormer blind, fp16 (check)
  E17  DRUNet-color, official DPIR protocol   E17b DRUNet-color, whole image + replicate pad (check)
Published numbers = Table 5 of the Restormer paper (arXiv 2111.09881, CVPR 2022; PSNR only, no SSIM). The paper puts
Restormer-blind and DRUNet in the same "single model for all noise levels" super-row and Restormer-non-blind in the other one.

Usage: python scripts/summarize_p5.py
"""
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paired_psnr import paired_stats  # noqa: E402

BTL = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATASETS = ['CBSD68', 'Kodak', 'McMaster', 'Urban100']
SIGMAS = [15, 25, 50]
# Restormer paper, Table 5 (verified against the arXiv PDF text), order: sigma 15, 25, 50
PUB = {
    'DRUNet': {'CBSD68': (34.30, 31.69, 28.51), 'Kodak': (35.31, 32.89, 29.86), 'McMaster': (35.40, 33.14, 30.08), 'Urban100': (34.81, 32.60, 29.61)},
    'Restormer blind': {'CBSD68': (34.39, 31.78, 28.59), 'Kodak': (35.44, 33.02, 30.00), 'McMaster': (35.55, 33.31, 30.29), 'Urban100': (35.06, 32.91, 30.02)},
    'Restormer non-blind': {'CBSD68': (34.40, 31.79, 28.60), 'Kodak': (35.47, 33.04, 30.01), 'McMaster': (35.61, 33.34, 30.30), 'Urban100': (35.13, 32.96, 30.02)},
}
# (label, experiment, protocol text)
MODELS = [
    ('DRUNet', 'E17_gaussian_color_drunet', 'official DPIR (4 overlapping quadrants), fp32'),
    ('Restormer blind', 'E16_gaussian_color_restormer_blind', 'whole image, fp32 (Urban100: fp16 when fp32 does not fit)'),
    ('Restormer non-blind', 'E16b_gaussian_color_restormer_nonblind', 'whole image, fp32 (Urban100: fp16 when fp32 does not fit)'),
]
EXTRA = [
    ('Restormer blind, fp16', 'E16c_gaussian_color_restormer_blind_fp16', 'whole image, fp16 autocast'),
    ('DRUNet, whole image', 'E17b_gaussian_color_drunet_fullimage', 'whole image + replicate pad to 8, fp32'),
]


def last_valid(exp):
    rows = [r for r in csv.DictReader(open(os.path.join(BTL, 'results', 'experiments.csv'))) if r['exp_id'] == exp and r['valid'] == 'yes']
    assert rows, f'no valid attempt for {exp}'
    r = rows[-1]
    return os.path.join(BTL, r['run_dir']), json.loads(r['metrics']), r['attempt']


def per_image(run_dir):
    """{(dataset, sigma): {name: row}} from per_image.csv"""
    out = {}
    for r in csv.DictReader(open(os.path.join(run_dir, 'per_image.csv'))):
        out.setdefault((r['dataset'], int(r['sigma'])), {})[r['name']] = r
    return out


def build(models):
    rows = []
    for label, exp, proto in models:
        d, m, attempt = last_valid(exp)
        for ds in DATASETS:
            for si, s in enumerate(SIGMAS):
                k = f'{ds.lower()}_s{s}'
                if f'{k}_psnr' not in m:
                    continue
                pub = PUB.get(label, {}).get(ds, [None] * 3)[si]
                rows.append({'dataset': ds, 'sigma': s, 'model': label, 'exp_id': exp, 'attempt': attempt, 'protocol': proto,
                             'n_images': m[f'{k}_n'], 'psnr': m[f'{k}_psnr'], 'ssim_skimage': m[f'{k}_ssim'], 'ssim_dpir': m[f'{k}_ssim_dpir'],
                             'noisy_psnr': m[f'{k}_noisy_psnr'], 'published_psnr': pub,
                             'psnr_minus_published': None if pub is None else round(m[f'{k}_psnr'] - pub, 4),
                             'params_M': m['params_M'], 'gflops_256': m['gflops_256'],
                             'forward_s_per_image': m[f'{k}_forward_s_per_image'], 's_per_image': m[f'{k}_s_per_image'],
                             'peak_vram_torch_alloc_mib': m[f'{k}_peak_vram_torch_alloc_mib'],
                             'n_fp16_fallback': m.get('n_fp16_fallback', 0) if ds == 'Urban100' else 0})
    return rows


main_rows, extra_rows = build(MODELS), build(EXTRA)
os.makedirs(os.path.join(BTL, 'results'), exist_ok=True)
allrows = main_rows + extra_rows
with open(os.path.join(BTL, 'results', 'P5_denoising.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(allrows[0]))
    w.writeheader()
    w.writerows(allrows)


def get(rows, model, ds, s):
    return next(r for r in rows if r['model'] == model and r['dataset'] == ds and r['sigma'] == s)


# ---------------- markdown ----------------
md = '### Main table: PSNR (dB) / SSIM, ours vs published (Restormer paper Table 5)\n\n'
md += ('| Dataset | sigma | Noisy | DRUNet ours | DRUNet pub. | Restormer blind ours | pub. | Restormer non-blind ours | pub. '
       '| Rest.blind - DRUNet (ours) | (published) |\n|---|---|---|---|---|---|---|---|---|---|---|\n')
for ds in DATASETS:
    for s in SIGMAS:
        d, b, nb = get(main_rows, 'DRUNet', ds, s), get(main_rows, 'Restormer blind', ds, s), get(main_rows, 'Restormer non-blind', ds, s)
        md += (f"| {ds} ({d['n_images']}) | {s} | {d['noisy_psnr']:.2f} | {d['psnr']:.2f} / {d['ssim_skimage']:.4f} | {d['published_psnr']:.2f} | "
               f"**{b['psnr']:.2f}** / {b['ssim_skimage']:.4f} | {b['published_psnr']:.2f} | {nb['psnr']:.2f} / {nb['ssim_skimage']:.4f} | {nb['published_psnr']:.2f} | "
               f"{b['psnr'] - d['psnr']:+.2f} | {b['published_psnr'] - d['published_psnr']:+.2f} |\n")
md += '\n### Max / mean |ours - published| (dB)\n\n| Model | mean abs | max abs | worst cell |\n|---|---|---|---|\n'
for label, _, _ in MODELS:
    dd = [(abs(r['psnr_minus_published']), r) for r in main_rows if r['model'] == label]
    worst = max(dd, key=lambda t: t[0])[1]
    md += (f"| {label} | {np.mean([a for a, _ in dd]):.3f} | {max(a for a, _ in dd):.3f} | {worst['dataset']} sigma {worst['sigma']} "
           f"({worst['psnr_minus_published']:+.3f}) |\n")
md += '\n### Complexity and speed (RTX 4060 Laptop 8 GB, one image at a time; params / GFLOPs for 1x3x256x256, 1 multiply-add = 1 FLOP)\n\n'
md += '| Model | Params (M) | GFLOPs @256 | ' + ' | '.join(f'{ds} fwd s/img' for ds in DATASETS) + ' |\n|---|---|---|' + '---|' * len(DATASETS) + '\n'
for label, _, _ in MODELS:
    r0 = get(main_rows, label, 'CBSD68', 25)
    cells = [f"{np.mean([get(main_rows, label, ds, s)['forward_s_per_image'] for s in SIGMAS]):.3f}" for ds in DATASETS]
    md += f"| {label} | {r0['params_M']:.2f} | {r0['gflops_256']:.1f} | " + ' | '.join(cells) + ' |\n'
for r_label in ('Restormer blind, fp16',):
    r0 = get(extra_rows, r_label, 'CBSD68', 25)
    cells = [f"{np.mean([get(extra_rows, r_label, ds, s)['forward_s_per_image'] for s in SIGMAS]):.3f}" for ds in DATASETS]
    md += f"| {r_label} (E16c, all images fp16) | {r0['params_M']:.2f} | {r0['gflops_256']:.1f} | " + ' | '.join(cells) + ' |\n'
md += ('\n(forward s/img = mean over the 3 sigmas; image sizes differ: CBSD68 481x321, Kodak 768x512, McMaster 500x500, Urban100 0.58-1.23 Mpixel, mostly 1024 on the long side. '
       'DRUNet and Restormer rows are fp32, EXCEPT Restormer on Urban100 where 51/100 images ran in fp16 (do not compare that cell); the E16c row is fp16 for every image. '
       'Peak VRAM (torch allocated, MiB), fp32: DRUNet ' + ' / '.join(f"{max(get(main_rows, 'DRUNet', ds, s)['peak_vram_torch_alloc_mib'] for s in SIGMAS):.0f}" for ds in DATASETS) +
       '; Restormer blind ' + ' / '.join(f"{max(get(main_rows, 'Restormer blind', ds, s)['peak_vram_torch_alloc_mib'] for s in SIGMAS):.0f}" for ds in DATASETS) +
       ' (CBSD68 / Kodak / McMaster / Urban100).)\n')

md += '\n### Checks (same images, same noise)\n\n| Check | Dataset | sigma | PSNR A | PSNR B | A - B |\n|---|---|---|---|---|---|\n'
for (la, a_lab), (lb, b_lab) in [(('Restormer blind, fp16', 'fp16'), ('Restormer blind', 'fp32')), (('DRUNet, whole image', 'whole image'), ('DRUNet', 'official split'))]:
    for ds in DATASETS:
        for s in SIGMAS:
            a, b = get(extra_rows + main_rows, la, ds, s), get(main_rows, lb, ds, s)
            md += f"| {la} - {lb} | {ds} | {s} | {a['psnr']:.3f} | {b['psnr']:.3f} | {a['psnr'] - b['psnr']:+.3f} |\n"

# ---- data check: Kodak24 as the 500x500 centre crop of the FFDNet repo (E18, E18b) vs the original 768x512 ----
md += '\n### Kodak24: original 768x512 (table above) vs 500x500 centre crop of the cszn/FFDNet repo (E18 / E18b)\n\n'
md += '| Model | sigma | original (ours) | crop (ours) | crop - original | published (original) |\n|---|---|---|---|---|---|\n'
kc = {'DRUNet': last_valid('E18b_kodak500crop_drunet')[1], 'Restormer blind': last_valid('E18_kodak500crop_restormer_blind')[1]}
for label in ('DRUNet', 'Restormer blind'):
    for si, s in enumerate(SIGMAS):
        o = get(main_rows, label, 'Kodak', s)
        c = kc[label][f'kodak500_ffdnet_crop_s{s}_psnr']
        md += f"| {label} | {s} | {o['psnr']:.3f} | {c:.3f} | {c - o['psnr']:+.3f} | {o['published_psnr']:.2f} |\n"

# ---- DRUNet whole image vs official split, by whether the image needs padding to a multiple of 8 (E17b vs E17) ----
pa, pb = per_image(last_valid('E17_gaussian_color_drunet')[0]), per_image(last_valid('E17b_gaussian_color_drunet_fullimage')[0])
md += '\n### DRUNet whole image (E17b) - official split (E17), PSNR per image, by padding need (replicate pad to a multiple of 8)\n\n'
md += '| sigma | H,W both multiples of 8: n, mean (min..max) | otherwise (padding needed): n, mean (min..max) |\n|---|---|---|\n'
pad_rows = []
for s in SIGMAS:
    cells = []
    for need_pad in (False, True):
        d = [float(pb[(ds, s)][n]['psnr']) - float(pa[(ds, s)][n]['psnr']) for ds in DATASETS for n in pa[(ds, s)]
             if ((int(pa[(ds, s)][n]['height']) % 8 != 0) or (int(pa[(ds, s)][n]['width']) % 8 != 0)) == need_pad]
        cells.append(f"{len(d)}, {np.mean(d):+.4f} ({min(d):+.3f}..{max(d):+.3f})")
        pad_rows.append({'sigma': s, 'needs_padding': need_pad, 'n': len(d), 'mean_diff': float(np.mean(d)), 'min_diff': min(d), 'max_diff': max(d)})
    md += f"| {s} | {cells[0]} | {cells[1]} |\n"
with open(os.path.join(BTL, 'results', 'P5_drunet_padding_check.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(pad_rows[0]))
    w.writeheader()
    w.writerows([{k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()} for r in pad_rows])
open(os.path.join(BTL, 'results', 'P5_denoising.md'), 'w').write(md)
print(md)

# ---------------- paired tests per dataset x sigma (per-image PSNR) ----------------
pi = {label: per_image(last_valid(exp)[0]) for label, exp, _ in MODELS + EXTRA}
pairs = [('Restormer blind', 'DRUNet'), ('Restormer non-blind', 'DRUNet'), ('Restormer non-blind', 'Restormer blind'),
         ('Restormer blind, fp16', 'Restormer blind'), ('DRUNet, whole image', 'DRUNet')]
pr = []
for a, b in pairs:
    for ds in DATASETS:
        for s in SIGMAS:
            A = {n: float(r['psnr']) for n, r in pi[a][(ds, s)].items()}
            B = {n: float(r['psnr']) for n, r in pi[b][(ds, s)].items()}
            st = paired_stats(A, B)
            pr.append({'A': a, 'B': b, 'dataset': ds, 'sigma': s, **st})
with open(os.path.join(BTL, 'results', 'P5_paired_tests.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(pr[0]))
    w.writeheader()
    for r in pr:
        w.writerow({k: (float(f'{v:.6g}') if isinstance(v, float) else v) for k, v in r.items()})
print('\npaired tests (A - B, per-image PSNR):')
for r in pr:
    if (r['A'], r['B']) in pairs[:1] + pairs[2:3]:
        print(f"  {r['A']} - {r['B']} {r['dataset']:9s} s{r['sigma']}: {r['mean_diff']:+.3f} dB CI95 [{r['ci95_lo']:+.3f}, {r['ci95_hi']:+.3f}] "
              f"A better {r['n_a_better']}/{r['n']}  p_t={r['p_ttest']:.1e}")
