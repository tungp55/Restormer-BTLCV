"""Collect the basicsr training log(s) of one P3 run: loss curve, validation PSNR, speed.

    python scripts/p3_loss_curve.py Restormer/experiments/<name> --out $RUN_DIR

Reads experiments/<name>/train_*.log (one file per start/resume, oldest first; if an iteration appears twice because a run
crashed after the last checkpoint and was resumed, the LAST occurrence wins) and writes
    <out>/loss_curve.csv      iter, lr, l_pix (training loss of the batch AT that iteration, printed every print_freq = 100 iterations by basicsr:
                              a single-batch value, noisy, smooth it before plotting), s_per_iter, val_psnr (only where validation ran);
                              E12 only: l1 (L1 term alone, same batch), fft_l1, fft_over_l1 (= 0.1 * fft_l1 / l1)
    <out>/train_summary.json  flat: n_log_points, train_iters, train_time_s (last segment, "Time consumed"), s_per_iter_median,
                              l_pix_last1000 (mean of the last 10 printed points), val_psnr_last, n_resumes, ...
    <out>/train_logs/*.log    copies of the raw logs
"""
import argparse
import csv
import glob
import json
import os
import re
import shutil

import numpy as np

IT = re.compile(r'iter:\s*([\d,]+), lr:\(([\d.e+-]+),?\)\] \[eta: [^,]*, time \(data\): ([\d.]+) \(([\d.]+)\)\] l_pix: ([\d.e+-]+)')
VAL = re.compile(r'Validation \S+,\s+# psnr: ([\d.]+)')
FFT = re.compile(r'\[L1FFTLoss\] call (\d+): l1=([\d.e+-]+)\s+fft_l1=([\d.e+-]+)\s+weighted fft/l1 = ([\d.]+)')
DONE = re.compile(r'Time consumed: (\d+):(\d+):(\d+)')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('exp_dir', help='Restormer/experiments/<name>')
    ap.add_argument('--out', default=os.environ.get('RUN_DIR'))
    a = ap.parse_args()
    logs = sorted(glob.glob(os.path.join(a.exp_dir, 'train_*.log')))
    assert logs, f'no train_*.log in {a.exp_dir}'
    os.makedirs(os.path.join(a.out, 'train_logs'), exist_ok=True)
    rows, secs, resumes = {}, [], 0
    last_it = 0
    for lg in logs:
        shutil.copy(lg, os.path.join(a.out, 'train_logs', os.path.basename(lg)))
        for line in open(lg, errors='replace'):
            m = IT.search(line)
            if m:
                last_it = int(m.group(1).replace(',', ''))  # basicsr prints iter with a thousands separator: 1,800
                rows.setdefault(last_it, {}).update(iter=last_it, lr=float(m.group(2)), s_per_iter=float(m.group(3)), l_pix=float(m.group(5)))
                continue
            m = VAL.search(line)
            if m and last_it in rows:
                rows[last_it]['val_psnr'] = float(m.group(1))
                continue
            m = FFT.search(line)
            if m:  # logged at the iteration it = call index (print_freq == log_every in our configs)
                r = rows.setdefault(int(m.group(1)), {})
                r.update(iter=int(m.group(1)), l1=float(m.group(2)), fft_l1=float(m.group(3)), fft_over_l1=float(m.group(4)))
                continue
            m = DONE.search(line)
            if m:
                secs.append(int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)))
            if 'Resuming training from' in line:
                resumes += 1
    its = sorted(k for k, r in rows.items() if 'l_pix' in r)
    cols = ['iter', 'lr', 'l_pix', 's_per_iter', 'val_psnr', 'l1', 'fft_l1', 'fft_over_l1']
    with open(os.path.join(a.out, 'loss_curve.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(cols)
        for k in sorted(rows):
            w.writerow([rows[k].get(c, '') for c in cols])
    sp = np.array([rows[k]['s_per_iter'] for k in its])
    vals = [(k, rows[k]['val_psnr']) for k in sorted(rows) if 'val_psnr' in rows[k]]
    s = dict(n_log_points=len(its), train_iters=its[-1] if its else 0, n_resumes=resumes, n_log_files=len(logs),
             train_time_s_last_segment=secs[-1] if secs else None,
             s_per_iter_median=float(np.median(sp)), s_per_iter_mean=float(sp.mean()),
             l_pix_last1000=float(np.mean([rows[k]['l_pix'] for k in its[-10:]])),  # mean of the last 10 sampled batch losses
             val_psnr_last=vals[-1][1] if vals else None, val_psnr_last_iter=vals[-1][0] if vals else None)
    fo = [rows[k]['fft_over_l1'] for k in sorted(rows) if 'fft_over_l1' in rows[k]]
    if fo:
        s['l1_last1000'] = float(np.mean([rows[k]['l1'] for k in sorted(rows) if 'l1' in rows[k]][-10:]))
        s['fft_weighted_over_l1_first'] = fo[0]
        s['fft_weighted_over_l1_last'] = fo[-1]
    json.dump(s, open(os.path.join(a.out, 'train_summary.json'), 'w'), indent=2)
    print(json.dumps(s, indent=2))


if __name__ == '__main__':
    main()
