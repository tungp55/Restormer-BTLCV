"""Parameters (M) and GFLOPs for a 1x3x256x256 input: Restormer (motion deblurring config), MPRNet, NAFNet-width64.

Usage:
    python scripts/model_complexity.py                              # all three models, prints a table
    python scripts/model_complexity.py --models nafnet --out c.json   # one model -> flat keys params_M, gflops_256
    (inside scripts/run.sh the table + $RUN_DIR/metrics.json are produced, see docs/09_baselines_gopro.md)
    python scripts/model_complexity.py --config configs/E13_small_plainFFN.yml --out c.json
        (P3) one network described by the `network_g` of a training YAML (also the BTL/ext variants) -> flat keys params_M, gflops_256

FLOPs are counted with torch.utils.flop_counter.FlopCounterMode (convs, matmuls/bmm/einsum, attention; no extra
package). That counter reports 1 multiply-add = 2 FLOPs; papers (Restormer, MPRNet, NAFNet; fvcore/thop) call ONE
multiply-add one "FLOP" (a.k.a. MAC), so we divide by 2 to be comparable with the published numbers.
Element-wise ops (activations, norms, softmax, cumsum of NAFNet's TLC) are not counted, as in fvcore.
Architectures with random weights: FLOPs do not depend on the weights.
"""
import argparse
import json
import os
import sys

import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from baseline_models import MODELS, build_model  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))  # BTL/ext


@torch.no_grad()
def complexity(model, size=256, device='cuda'):
    """Returns (params in millions, GFLOPs with 1 multiply-add = 1 FLOP) for a 1x3xSIZExSIZE input."""
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    model = model.to(device).eval()
    x = torch.rand(1, 3, size, size, device=device)
    counter = FlopCounterMode(display=False)
    with counter:
        model(x)
    return params_m, counter.get_total_flops() / 2 / 1e9


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--models', default=','.join(MODELS), help='comma separated subset of ' + ','.join(MODELS))
    ap.add_argument('--size', type=int, default=256)
    ap.add_argument('--config', default=None, help='YAML with network_g (BTL/ext types allowed); measures only that network')
    ap.add_argument('--out', default=os.path.join(os.environ['RUN_DIR'], 'metrics.json') if 'RUN_DIR' in os.environ else None,
                    help='write flat JSON here (default $RUN_DIR/metrics.json)')
    args = ap.parse_args()
    names = args.models.split(',')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    res = {}
    if args.config:  # P3: one network from a training YAML
        import yaml
        import ext
        names = []
        net = ext.build_network(yaml.safe_load(open(args.config))['network_g'])
        res['config'] = complexity(net, args.size, device)
    print(f'input 1x3x{args.size}x{args.size}, GFLOPs = multiply-adds / 1e9 (convention of the papers)')
    print(f'{"model":<10} {"params (M)":>12} {"GFLOPs":>10}')
    if args.config:
        print(f'{args.config}: {res["config"][0]:.3f} M params, {res["config"][1]:.2f} GFLOPs', flush=True)
    for n in names:
        res[n] = complexity(build_model(n)[0], args.size, device)
        print(f'{n:<10} {res[n][0]:>12.2f} {res[n][1]:>10.2f}', flush=True)

    flat = {}
    for n, (p, g) in res.items():
        pre = '' if len(res) == 1 else n + '_'
        flat[f'{pre}params_M'] = round(p, 3)
        flat[f'{pre}gflops_{args.size}'] = round(g, 2)
    if args.out:
        json.dump(flat, open(args.out, 'w'), indent=2)
        print('wrote', args.out)


if __name__ == '__main__':
    main()
