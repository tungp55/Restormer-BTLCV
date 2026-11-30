"""Derive a short smoke-test config from a P3 training YAML (same network / loss / data, only the schedule is shortened).

    python scripts/p3_smoke_config.py configs/E12_small_L1_fft.yml out.yml --iters 400

Changes: name -> smoke_<name> (own experiments/ and tb_logger/ folder, never mixes with the real run), total_iter / iters = N,
LR periods = [0.3 N, 0.7 N] (same 30/70 split), val_freq = save_checkpoint_freq = N/2. Everything else is copied.
"""
import argparse

import yaml

ap = argparse.ArgumentParser()
ap.add_argument('src')
ap.add_argument('dst')
ap.add_argument('--iters', type=int, default=400)
a = ap.parse_args()
n = a.iters
c = yaml.safe_load(open(a.src))
c['name'] = 'smoke_' + c['name']
c['datasets']['train']['iters'] = [n]
c['train']['total_iter'] = n
c['train']['scheduler']['periods'] = [int(0.3 * n), n - int(0.3 * n)]
c['val']['val_freq'] = n // 2
c['logger']['save_checkpoint_freq'] = n // 2
yaml.safe_dump(c, open(a.dst, 'w'), sort_keys=False)
print(f'wrote {a.dst} (name {c["name"]}, {n} iters)')
