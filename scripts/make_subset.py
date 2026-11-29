"""Create a small random subset of paired crops using symlinks (no extra disk space).

Usage (from Restormer/Motion_Deblurring):
    python ../../scripts/make_subset.py --src Datasets/train/GoPro --dst Datasets/train/GoPro_sub2k --n 2000
    python ../../scripts/make_subset.py --src Datasets/val/GoPro   --dst Datasets/val/GoPro_sub100 --n 100
"""
import argparse
import os
import random

parser = argparse.ArgumentParser()
parser.add_argument('--src', required=True, help='folder with input_crops/ and target_crops/')
parser.add_argument('--dst', required=True)
parser.add_argument('--n', type=int, required=True)
parser.add_argument('--seed', type=int, default=0)
args = parser.parse_args()

names = sorted(os.listdir(os.path.join(args.src, 'input_crops')))
random.Random(args.seed).shuffle(names)
names = sorted(names[:args.n])
for sub in ('input_crops', 'target_crops'):
    os.makedirs(os.path.join(args.dst, sub), exist_ok=True)
    for name in names:
        link = os.path.join(args.dst, sub, name)
        if not os.path.exists(link):
            os.symlink(os.path.abspath(os.path.join(args.src, sub, name)), link)
print(f'{len(names)} pairs -> {args.dst}')
