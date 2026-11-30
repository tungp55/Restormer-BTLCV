"""P1 summary: Restormer vs MPRNet vs NAFNet on GoPro test (1111 images) -> results/P1_baselines_gopro.{csv,md}, P1_paired_tests.csv.

Reads results/experiments.csv: for every experiment the LAST attempt with valid=yes (so a failed / re-run attempt is handled).
Rows: E04 (Restormer, full-frame fp16 = the reference protocol), E03 (Restormer, tiled 720/64 fp32; shown because it is how
Restormer's number depends on the protocol), E06 (MPRNet), E07 (NAFNet + TLC). Params / GFLOPs of every model come from E07b.
Paired per-image PSNR tests (scripts/paired_psnr.py) are computed between E04 and each baseline on the same 1111 images.

Usage: python scripts/summarize_p1.py
"""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paired_psnr import paired_stats, read_col  # noqa: E402

BTL = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
# (row label, experiment, model key for E07b, published PSNR, published SSIM, protocol text for the table)
ROWS = [
    ('Restormer', 'E04_gopro_eval_fullframe_fp16', 'restormer', 32.92, 0.961, 'full-frame, fp16'),
    ('Restormer', 'E03_gopro_eval_pretrained', 'restormer', 32.92, 0.961, 'tiled 720/64, fp32'),
    ('MPRNet', 'E06_gopro_eval_mprnet', 'mprnet', 32.66, 0.959, 'full-frame, fp16'),
    ('NAFNet-w64 (TLC)', 'E07_gopro_eval_nafnet', 'nafnet', 33.69, 0.967, 'full-frame, fp16, TLC'),
]
PAIRS = [('E04_gopro_eval_fullframe_fp16', 'E06_gopro_eval_mprnet'), ('E04_gopro_eval_fullframe_fp16', 'E07_gopro_eval_nafnet'),
         ('E07_gopro_eval_nafnet', 'E06_gopro_eval_mprnet'), ('E03_gopro_eval_pretrained', 'E07_gopro_eval_nafnet')]


def last_valid(exp):
    """(attempt dir, metrics dict) of the last valid=yes attempt of `exp` in results/experiments.csv."""
    rows = [r for r in csv.DictReader(open(os.path.join(BTL, 'results', 'experiments.csv'))) if r['exp_id'] == exp and r['valid'] == 'yes']
    assert rows, f'no valid attempt for {exp}'
    r = rows[-1]
    return os.path.join(BTL, r['run_dir']), json.loads(r['metrics']), r['attempt']


cx = last_valid('E07b_model_complexity')[1]
out = []
for label, exp, key, p_psnr, p_ssim, proto in ROWS:
    d, m, attempt = last_valid(exp)
    assert m['n_images'] == 1111, (exp, m['n_images'])
    out.append({'model': label, 'protocol': proto, 'exp_id': exp, 'attempt': attempt, 'n_images': m['n_images'],
                'psnr': m['psnr'], 'ssim_basicsr': m['ssim_basicsr'], 'ssim_skimage': m['ssim_skimage'],
                'published_psnr': p_psnr, 'published_ssim': p_ssim, 'psnr_minus_published': m['psnr'] - p_psnr,
                'params_M': cx[f'{key}_params_M'], 'gflops_256': cx[f'{key}_gflops_256'],
                's_per_image': m.get('s_per_image', m.get('inference_wall_s_per_image')),  # E03 only has the whole-process definition
                'forward_s_per_image': m['forward_s_per_image'],
                'vram_torch_alloc_mib': m['peak_vram_torch_allocated_mib'], 'vram_nvidia_smi_mib': m['peak_vram_nvidia_smi_mib'],
                'input_psnr': m['input_psnr']})

os.makedirs(os.path.join(BTL, 'results'), exist_ok=True)
with open(os.path.join(BTL, 'results', 'P1_baselines_gopro.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    for r in out:
        w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

hdr = '| Model | Protocol | PSNR (dB) | SSIM (b) basicsr 3D | SSIM (a) skimage | Published PSNR / SSIM | Params (M) | GFLOPs @256² | s/img | VRAM torch (GiB) | VRAM nvidia-smi (MiB) |\n|---|---|---|---|---|---|---|---|---|---|---|\n'
md = hdr + ''.join(
    f"| {r['model']} | {r['protocol']} | **{r['psnr']:.3f}** | {r['ssim_basicsr']:.4f} | {r['ssim_skimage']:.4f} | {r['published_psnr']} / {r['published_ssim']} | "
    f"{r['params_M']:.2f} | {r['gflops_256']:.1f} | {r['s_per_image']:.2f} | {r['vram_torch_alloc_mib'] / 1024:.2f} | {r['vram_nvidia_smi_mib']:.0f} |\n" for r in out)
md += f"| (blurry input) | | {out[0]['input_psnr']:.3f} | | | | | | | | |\n"
open(os.path.join(BTL, 'results', 'P1_baselines_gopro.md'), 'w').write(md)
print(md)

# ---- paired per-image PSNR (d = A - B), same 1111 images ----
pr = []
for a_exp, b_exp in PAIRS:
    a_dir, b_dir = last_valid(a_exp)[0], last_valid(b_exp)[0]
    s = paired_stats(read_col(os.path.join(a_dir, 'per_image.csv')), read_col(os.path.join(b_dir, 'per_image.csv')))
    pr.append({'A': a_exp, 'B': b_exp, **s})
    print(f"{a_exp.split('_')[0]} - {b_exp.split('_')[0]}: mean {s['mean_diff']:+.3f} dB  CI95 [{s['ci95_lo']:+.3f}, {s['ci95_hi']:+.3f}]  "
          f"A better on {s['n_a_better']}/{s['n']} ({100 * s['frac_a_better']:.1f}%)  median {s['median_diff']:+.3f}  "
          f"p_t={s['p_ttest']:.1e} p_w={s['p_wilcoxon']:.1e}")
with open(os.path.join(BTL, 'results', 'P1_paired_tests.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(pr[0]))
    w.writeheader()
    for r in pr:
        w.writerow({k: (float(f'{v:.6g}') if isinstance(v, float) else v) for k, v in r.items()})

# ---- NAFNet variants on the 112-image subset of E05 (TLC on/off, fp16/fp32) + Restormer / MPRNet restricted to the same images ----
sub = [l.strip() for l in open(os.path.join(BTL, 'runs/E05_gopro_tile_sweep/subset_files.txt')) if l.strip()]
VAR = [('NAFNet TLC, full-frame fp16 (= E07)', 'E07_gopro_eval_nafnet'), ('NAFNet noTLC, full-frame fp16', 'E07c_gopro_eval_nafnet_noTLC_subset112'),
       ('NAFNet TLC, full-frame fp32', 'E07d_gopro_eval_nafnet_fp32_subset112'), ('Restormer full-frame fp16 (= E04)', 'E04_gopro_eval_fullframe_fp16'),
       ('MPRNet full-frame fp16 (= E06)', 'E06_gopro_eval_mprnet')]
P = {e: read_col(os.path.join(last_valid(e)[0], 'per_image.csv')) for _, e in VAR}
Sb = {e: read_col(os.path.join(last_valid(e)[0], 'per_image.csv'), 'ssim_basicsr') for _, e in VAR}
rows = [{'config': lab, 'exp_id': e, 'n': len(sub), 'psnr': sum(P[e][n] for n in sub) / len(sub), 'ssim_basicsr': sum(Sb[e][n] for n in sub) / len(sub)} for lab, e in VAR]
with open(os.path.join(BTL, 'results', 'P1_nafnet_variants_subset112.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    for r in rows:
        w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
print('\n112-image subset (E05):')
for r in rows:
    print(f"  {r['config']:38s} PSNR {r['psnr']:.3f}  SSIM(b) {r['ssim_basicsr']:.4f}")
# Restormer's best tile setting of E05 (tile 384 / overlap 64, fp32; picked on this same subset, so slightly optimistic for Restormer)
T384 = os.path.join(BTL, 'runs/E05_gopro_tile_sweep/2026-11-29_22-59-56/per_image.csv')
P['E05_tile384'] = read_col(T384)
print(f"  {'Restormer tile 384/64 fp32 (E05)':38s} PSNR {sum(P['E05_tile384'][n] for n in sub) / len(sub):.3f}")
PAIRS_SUB = [(VAR[0][1], VAR[1][1]), (VAR[0][1], VAR[2][1]), (VAR[1][1], VAR[3][1]), (VAR[0][1], VAR[3][1]), (VAR[0][1], 'E05_tile384'), (VAR[1][1], 'E05_tile384')]
pr = []
for a, b in PAIRS_SUB:
    s = paired_stats(P[a], P[b], sub)
    pr.append({'A': a, 'B': b, 'max_abs_diff': max(abs(P[a][n] - P[b][n]) for n in sub), **s})
    print(f"  {a.split('_')[0]} - {b.split('_')[0]}: mean {s['mean_diff']:+.4f} dB  CI95 [{s['ci95_lo']:+.4f}, {s['ci95_hi']:+.4f}]  "
          f"A better on {s['n_a_better']}/{s['n']}  max|d| {pr[-1]['max_abs_diff']:.4f}  p_t={s['p_ttest']:.1e}")
with open(os.path.join(BTL, 'results', 'P1_paired_tests_subset112.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(pr[0]))
    w.writeheader()
    for r in pr:
        w.writerow({k: (float(f'{v:.6g}') if isinstance(v, float) else v) for k, v in r.items()})
