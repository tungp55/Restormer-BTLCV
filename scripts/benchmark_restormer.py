"""Measure training speed and peak VRAM of Restormer on this GPU with random tensors.

Usage (from BTL/Restormer):
    python ../scripts/benchmark_restormer.py            # full model, progressive stages
    python ../scripts/benchmark_restormer.py --small    # reduced model
"""
import argparse
import time

import torch
import torch.nn.functional as F

from basicsr.models.archs.restormer_arch import Restormer

parser = argparse.ArgumentParser()
parser.add_argument('--small', action='store_true', help='dim 24, num_blocks [2,3,3,4]')
parser.add_argument('--amp', action='store_true', help='use bf16 autocast')
parser.add_argument('--iters', type=int, default=20)
args = parser.parse_args()

if args.small:
    net = Restormer(dim=24, num_blocks=[2, 3, 3, 4], num_refinement_blocks=2)
else:
    net = Restormer()  # paper config: dim 48, num_blocks [4,6,6,8]
net = net.cuda().train()
opt = torch.optim.AdamW(net.parameters(), lr=3e-4)
n_params = sum(p.numel() for p in net.parameters()) / 1e6
print(f'params: {n_params:.2f} M | amp: {args.amp}')

# (batch, patch) pairs of the paper's progressive schedule, per GPU
stages = [(8, 128), (5, 160), (4, 192), (2, 256), (1, 320), (1, 384), (4, 128), (2, 128)]
for bs, ps in stages:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    x = torch.rand(bs, 3, ps, ps, device='cuda')
    y = torch.rand(bs, 3, ps, ps, device='cuda')
    try:
        for i in range(args.iters + 3):
            if i == 3:  # warmup done
                torch.cuda.synchronize()
                t0 = time.time()
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=args.amp):
                loss = F.l1_loss(net(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        dt = (time.time() - t0) / args.iters
        mem = torch.cuda.max_memory_allocated() / 2**30
        print(f'batch {bs:2d} patch {ps:3d}: {dt:.3f} s/iter, peak VRAM {mem:.2f} GiB')
    except torch.cuda.OutOfMemoryError:
        print(f'batch {bs:2d} patch {ps:3d}: OOM')
        opt.zero_grad(set_to_none=True)
    del x, y
