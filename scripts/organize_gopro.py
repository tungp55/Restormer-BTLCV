"""Convert official GOPRO_Large layout into the input/target layout expected by Restormer.

GOPRO_Large/{train,test}/GOPRxxxx_xx_xx/{blur,sharp}/000001.png
  -> Datasets/Downloads/GoPro/{input,target}/GOPRxxxx_xx_xx-000001.png   (train)
  -> Datasets/test/GoPro/{input,target}/GOPRxxxx_xx_xx-000001.png        (test)

Files are moved (not copied) to save disk space.

Usage (from Restormer/Motion_Deblurring):
    python ../../scripts/organize_gopro.py --src Datasets/Downloads
"""
import argparse
import os
import shutil
from glob import glob

parser = argparse.ArgumentParser()
parser.add_argument('--src', default='Datasets/Downloads', help='folder containing train/ and test/')
args = parser.parse_args()

targets = {
    'train': 'Datasets/Downloads/GoPro',
    'test': 'Datasets/test/GoPro',
}
for split, dst in targets.items():
    for sub in ('input', 'target'):
        os.makedirs(os.path.join(dst, sub), exist_ok=True)
    n = 0
    for seq in sorted(glob(os.path.join(args.src, split, 'GOPR*'))):
        seq_name = os.path.basename(seq)
        for blur in sorted(glob(os.path.join(seq, 'blur', '*.png'))):
            fname = f'{seq_name}-{os.path.basename(blur)}'
            sharp = os.path.join(seq, 'sharp', os.path.basename(blur))
            shutil.move(blur, os.path.join(dst, 'input', fname))
            shutil.move(sharp, os.path.join(dst, 'target', fname))
            n += 1
    print(f'{split}: {n} pairs -> {dst}')
