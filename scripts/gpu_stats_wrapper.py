"""Run an unmodified python script and record model-forward time and peak GPU memory.

Usage (from the script's working directory):
    python /path/to/scripts/gpu_stats_wrapper.py --out gpu_stats.json -- test.py --dataset GoPro ...

How: the script is executed with runpy; before that, `Restormer.forward` (basicsr restormer_arch) is
wrapped with cuda.synchronize() + a timer, and torch peak-memory counters are reset. test.py itself
is not touched. Stats are written in a `finally`, so they are also saved when the script OOMs.

Output keys (flat JSON):
  forward_calls, forward_s_total, forward_s_mean, forward_s_median, forward_s_first,
  forward_s_mean_excl_first, peak_vram_torch_allocated_mib, peak_vram_torch_reserved_mib, wall_s
"""
import argparse
import atexit
import json
import os
import runpy
import sys
import time

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
ap.add_argument('script')
ap.add_argument('script_args', nargs=argparse.REMAINDER)
args = ap.parse_args()

from basicsr.models.archs import restormer_arch  # noqa: E402

times = []
_orig_forward = restormer_arch.Restormer.forward


def _timed_forward(self, *a, **kw):
    torch.cuda.synchronize()
    t = time.perf_counter()
    out = _orig_forward(self, *a, **kw)
    torch.cuda.synchronize()
    times.append(time.perf_counter() - t)
    return out


restormer_arch.Restormer.forward = _timed_forward
t_start = time.perf_counter()


def dump():
    t = np.array(times) if times else np.zeros(1)
    st = {
        'forward_calls': len(times),
        'forward_s_total': float(t.sum()),
        'forward_s_mean': float(t.mean()),
        'forward_s_median': float(np.median(t)),
        'forward_s_first': float(t[0]),
        'forward_s_mean_excl_first': float(t[1:].mean()) if len(t) > 1 else float(t[0]),
        'peak_vram_torch_allocated_mib': torch.cuda.max_memory_allocated() / 2 ** 20,
        'peak_vram_torch_reserved_mib': torch.cuda.max_memory_reserved() / 2 ** 20,
        'wall_s': time.perf_counter() - t_start,
    }
    json.dump(st, open(args.out, 'w'), indent=2)


atexit.register(dump)  # also runs after an uncaught exception such as CUDA OOM
torch.cuda.reset_peak_memory_stats()
script = os.path.abspath(args.script)
sys.argv = [args.script] + [a for a in args.script_args if a != '--']
sys.path.insert(0, os.path.dirname(script))  # like `python script.py` (finds utils.py)
runpy.run_path(script, run_name='__main__')
