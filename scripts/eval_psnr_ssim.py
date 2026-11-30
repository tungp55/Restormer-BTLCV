"""PSNR / SSIM between predicted images and ground truth (reusable for any experiment).

PSNR : MATLAB `psnr` convention -- uint8 RGB, MSE over all pixels and channels, 10*log10(255^2/MSE).
SSIM : two implementations
  (a) ssim_skimage : skimage.metrics.structural_similarity(gt, pred, channel_axis=2, data_range=255,
                     gaussian_weights=True, sigma=1.5, use_sample_covariance=False)
                     -> 2D SSIM per channel, then averaged (the usual "MATLAB-like" python recipe).
  (b) ssim_basicsr : basicsr.metrics.calculate_ssim(pred, gt, crop_border=0, test_y_channel=False).
                     In this repo's Restormer/ it is a 3D SSIM (11x11x11 Gaussian over the HxWx3
                     volume, replicate padding) meant to match MATLAB `ssim` on RGB, and it hard-codes
                     .cuda() -> this part runs sequentially in the main process on the GPU.
With --input_dir the same metrics are computed for blurry input vs GT (the "identity" baseline).

Usage:
    python scripts/eval_psnr_ssim.py --pred_dir P --gt_dir G [--input_dir I] [--out_dir D] [--file_list L]
--file_list L : text file with image stems (or file names), one per line; only these images are evaluated
                (pred/gt/input dirs may contain more files; every listed stem must exist in all of them).
--paper_psnr / --paper_ssim : published numbers used for the *_delta_vs_paper keys (default: Restormer's 32.92 / 0.961).
Writes D/per_image.csv and D/metrics.json (flat). D defaults to $RUN_DIR.
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

import cv2
import numpy as np
from natsort import natsorted
from skimage.metrics import structural_similarity

cv2.setNumThreads(1)
EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')

# paper (Restormer, GoPro test)
PAPER = {'paper_psnr': 32.92, 'paper_ssim': 0.961}


def list_images(d):
    names = [f for f in os.listdir(d) if f.lower().endswith(EXTS)]
    stems = {}
    for f in names:
        s = os.path.splitext(f)[0]
        assert s not in stems, f'duplicate stem {s} in {d}'
        stems[s] = os.path.join(d, f)
    return stems


def read_rgb(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    assert img is not None, f'cannot read {path}'
    return np.ascontiguousarray(img[:, :, ::-1])  # BGR -> RGB, uint8


def psnr_matlab(a, b):
    """MATLAB psnr for uint8: peak 255, MSE over all elements."""
    d = a.astype(np.int32) - b.astype(np.int32)
    mse = float((d * d).sum(dtype=np.int64)) / d.size
    return float('inf') if mse == 0 else 10.0 * math.log10(255.0 ** 2 / mse)


def ssim_skimage(gt, pred):
    return float(structural_similarity(gt, pred, channel_axis=2, data_range=255,
                                       gaussian_weights=True, sigma=1.5,
                                       use_sample_covariance=False))


def _cpu_metrics(task):
    name, pred_path, gt_path, in_path = task
    gt = read_rgb(gt_path)
    pred = read_rgb(pred_path)
    assert pred.shape == gt.shape, f'{name}: pred {pred.shape} != gt {gt.shape}'
    out = {'name': name, 'psnr': psnr_matlab(pred, gt), 'ssim_skimage': ssim_skimage(gt, pred)}
    if in_path:
        inp = read_rgb(in_path)
        assert inp.shape == gt.shape, f'{name}: input {inp.shape} != gt {gt.shape}'
        out['input_psnr'] = psnr_matlab(inp, gt)
        out['input_ssim_skimage'] = ssim_skimage(gt, inp)
    return out


def _load_for_basicsr(task):
    name, pred_path, gt_path, in_path = task
    return (name, read_rgb(pred_path), read_rgb(gt_path), read_rgb(in_path) if in_path else None)


def basicsr_ssim_all(tasks, log_every):
    """basicsr SSIM (3D, GPU) sequentially; images are read by threads with bounded prefetch."""
    import torch
    if not torch.cuda.is_available():
        raise SystemExit('basicsr SSIM needs CUDA (hard-coded .cuda()); use --skip_basicsr to skip it')
    from basicsr.metrics import calculate_ssim
    res = {}
    with ThreadPoolExecutor(3) as ex:
        q, it = deque(), iter(tasks)
        for _ in range(6):
            t = next(it, None)
            if t is not None:
                q.append(ex.submit(_load_for_basicsr, t))
        done = 0
        while q:
            name, pred, gt, inp = q.popleft().result()
            t = next(it, None)
            if t is not None:
                q.append(ex.submit(_load_for_basicsr, t))
            r = {'ssim_basicsr': float(calculate_ssim(pred, gt, crop_border=0, test_y_channel=False))}
            if inp is not None:
                r['input_ssim_basicsr'] = float(calculate_ssim(inp, gt, crop_border=0, test_y_channel=False))
            res[name] = r
            done += 1
            if done % log_every == 0:
                print(f'  [basicsr ssim] {done}/{len(tasks)}', flush=True)
    return res


def stats(prefix, vals):
    v = np.array([x for x in vals if np.isfinite(x)], dtype=np.float64)
    return {f'{prefix}_std': float(v.std()), f'{prefix}_min': float(v.min()),
            f'{prefix}_max': float(v.max()), f'{prefix}_median': float(np.median(v))}


def mean_finite(vals):
    v = [x for x in vals if np.isfinite(x)]
    return float(np.mean(v))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pred_dir', required=True)
    ap.add_argument('--gt_dir', required=True)
    ap.add_argument('--input_dir', default=None, help='blurry inputs (for the identity baseline)')
    ap.add_argument('--out_dir', default=os.environ.get('RUN_DIR'), help='default: $RUN_DIR')
    ap.add_argument('--workers', type=int, default=6, help='CPU processes (capped at 6)')
    ap.add_argument('--skip_basicsr', action='store_true', help='skip basicsr SSIM (needs GPU)')
    ap.add_argument('--extra_json', default=None, help='flat JSON merged into metrics.json')
    ap.add_argument('--file_list', default=None, help='evaluate only the stems listed in this text file (one per line)')
    ap.add_argument('--paper_psnr', type=float, default=PAPER['paper_psnr'], help='published PSNR of the evaluated model (default: Restormer)')
    ap.add_argument('--paper_ssim', type=float, default=PAPER['paper_ssim'], help='published SSIM of the evaluated model (default: Restormer)')
    args = ap.parse_args()
    PAPER.update(paper_psnr=args.paper_psnr, paper_ssim=args.paper_ssim)
    if not args.out_dir:
        sys.exit('--out_dir is required when $RUN_DIR is not set')
    os.makedirs(args.out_dir, exist_ok=True)
    workers = max(1, min(args.workers, 6))

    pred, gt = list_images(args.pred_dir), list_images(args.gt_dir)
    inp = list_images(args.input_dir) if args.input_dir else None
    if args.file_list:
        keep = [os.path.splitext(l.strip())[0] for l in open(args.file_list) if l.strip() and not l.lstrip().startswith('#')]
        assert len(set(keep)) == len(keep), 'duplicate entries in --file_list'
        for what, d in (('pred', pred), ('gt', gt)) + ((('input', inp),) if inp is not None else ()):
            miss = [k for k in keep if k not in d]
            assert not miss, f'{len(miss)} names from --file_list missing in {what} dir: {miss[:5]}'
        pred = {k: pred[k] for k in keep}
        gt = {k: gt[k] for k in keep}
        if inp is not None:
            inp = {k: inp[k] for k in keep}
        print(f'--file_list {args.file_list}: evaluating {len(keep)} images', flush=True)
    assert set(pred) == set(gt), (f'pred/gt file lists differ: only-in-pred={sorted(set(pred) - set(gt))[:5]} '
                                  f'only-in-gt={sorted(set(gt) - set(pred))[:5]} ({len(pred)} vs {len(gt)})')
    if inp is not None:
        assert set(inp) == set(gt), f'input/gt file lists differ ({len(inp)} vs {len(gt)})'
    names = natsorted(gt)
    n = len(names)
    assert n > 0, 'no images'
    tasks = [(s, pred[s], gt[s], inp[s] if inp else None) for s in names]
    print(f'{n} images | pred={args.pred_dir} | gt={args.gt_dir} | input={args.input_dir} | workers={workers}', flush=True)

    t0 = time.time()
    rows = {}
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap(_cpu_metrics, tasks, chunksize=4), 1):
            rows[r['name']] = r
            if i % 100 == 0:
                print(f'  [psnr/ssim_skimage] {i}/{n}  ({time.time() - t0:.0f}s)', flush=True)
    t1 = time.time()
    if not args.skip_basicsr:
        print('basicsr SSIM (3D, GPU) ...', flush=True)
        for name, r in basicsr_ssim_all(tasks, 100).items():
            rows[name].update(r)
    print(f'done: cpu {t1 - t0:.0f}s, basicsr {time.time() - t1:.0f}s', flush=True)

    has_in, has_b = inp is not None, not args.skip_basicsr
    cols = ['name', 'psnr', 'ssim_skimage'] + (['ssim_basicsr'] if has_b else [])
    if has_in:
        cols += ['input_psnr', 'input_ssim_skimage'] + (['input_ssim_basicsr'] if has_b else [])
        cols += ['psnr_gain', 'ssim_skimage_gain']
    for s in names:
        r = rows[s]
        if has_in:
            r['psnr_gain'] = r['psnr'] - r['input_psnr']
            r['ssim_skimage_gain'] = r['ssim_skimage'] - r['input_ssim_skimage']
    with open(os.path.join(args.out_dir, 'per_image.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(cols)
        for s in names:
            w.writerow([rows[s]['name']] + [f'{rows[s][c]:.6f}' for c in cols[1:]])

    col = lambda k: [rows[s][k] for s in names]
    m = {'n_images': n}
    m['psnr'] = mean_finite(col('psnr'))
    m['ssim_skimage'] = mean_finite(col('ssim_skimage'))
    if has_b:
        m['ssim_basicsr'] = mean_finite(col('ssim_basicsr'))
    m['n_inf_psnr'] = int(sum(not np.isfinite(x) for x in col('psnr')))
    m.update(stats('psnr', col('psnr')))
    m.update(stats('ssim_skimage', col('ssim_skimage')))
    if has_in:
        m['input_psnr'] = mean_finite(col('input_psnr'))
        m['input_ssim_skimage'] = mean_finite(col('input_ssim_skimage'))
        if has_b:
            m['input_ssim_basicsr'] = mean_finite(col('input_ssim_basicsr'))
        m['n_inf_input_psnr'] = int(sum(not np.isfinite(x) for x in col('input_psnr')))
        m['psnr_gain'] = m['psnr'] - m['input_psnr']
        m['ssim_skimage_gain'] = m['ssim_skimage'] - m['input_ssim_skimage']
        m['n_psnr_worse_than_input'] = int(sum(g < 0 for g in col('psnr_gain')))
    m['psnr_delta_vs_paper'] = m['psnr'] - PAPER['paper_psnr']
    m['ssim_skimage_delta_vs_paper'] = m['ssim_skimage'] - PAPER['paper_ssim']
    if has_b:
        m['ssim_basicsr_delta_vs_paper'] = m['ssim_basicsr'] - PAPER['paper_ssim']
    m.update(PAPER)
    if args.extra_json:
        m.update(json.load(open(args.extra_json)))
    with open(os.path.join(args.out_dir, 'metrics.json'), 'w') as f:
        json.dump(m, f, indent=2)
    print(json.dumps(m, indent=2), flush=True)


if __name__ == '__main__':
    main()
