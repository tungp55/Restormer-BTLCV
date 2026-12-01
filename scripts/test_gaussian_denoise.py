"""Gaussian colour denoising evaluation (P5): inference + PSNR/SSIM + timing, ONE image at a time, any denoiser of
scripts/denoise_models.py.  Same protocol for Restormer (E16) and the DRUNet baseline (E17).

    python scripts/test_gaussian_denoise.py --model restormer_blind --result_dir R --sigmas 15,25,50
    python scripts/test_gaussian_denoise.py --model restormer_sigma --result_dir R          # per-sigma checkpoints
    python scripts/test_gaussian_denoise.py --model drunet --result_dir R                   # DPIR protocol, model told sigma

Protocol = Restormer/Denoising/test_gaussian_color_denoising.py (identical to DPIR/main_dpir_denoising.py up to 1 float32 ulp):
  img = uint8 RGB / 255 (float32);  np.random.seed(0);  img += np.random.normal(0, sigma/255, img.shape)   <- per image, NOT clipped
  -> network (float32, whole image; Restormer reflect-pads to a multiple of 8) -> clamp(0,1) -> img_as_ubyte -> PNG
  PSNR: 10*log10(255^2/MSE) on the uint8 RGB image (all pixels and channels), averaged over images (= Restormer's
  evaluate_gaussian_color_denoising.py, which reads back the PNGs).  The seed is reset for every image, so the noise of an image
  depends only on its shape and sigma (not on the file order).
  SSIM: skimage 2D SSIM per channel (gaussian 11x11, sigma 1.5, data_range 255) averaged over R,G,B ("SSIM (a)" of the
  deblurring tables); `ssim_dpir` = DPIR's own calculate_ssim for cross-checking. The Restormer paper reports PSNR only.
  Datasets: <data_root>/<name>/*.png|*.tif (CBSD68, Kodak, McMaster, Urban100 by default; missing folders are skipped).

--precision fp16 runs the forward under torch.autocast(float16) (weights stay fp32).  --oom_fallback fp16: if an image does not fit
the GPU in fp32, retry THAT image in fp16 (recorded in the `precision` column of per_image.csv and `n_fp16_fallback` in metrics).
Outputs: PNGs in <result_dir>/<dataset>/<sigma>/; $RUN_DIR/per_image.csv and $RUN_DIR/metrics.json (flat: <dataset>_s<sigma>_psnr ...).
Timing: forward only, torch.cuda.synchronize(), one untimed warm-up forward per loaded model; `s_per_image` also includes
noise generation, PNG write and metrics.
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from glob import glob

import cv2
import numpy as np
import torch
from natsort import natsorted
from skimage import img_as_ubyte

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from denoise_models import BTL, _import_dpir, build_denoiser  # noqa: E402
from eval_psnr_ssim import psnr_matlab, ssim_skimage  # noqa: E402
from model_complexity import complexity  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--model', required=True, choices=['restormer_blind', 'restormer_sigma', 'drunet'])
ap.add_argument('--sigmas', default='15,25,50')
ap.add_argument('--datasets', default='CBSD68,Kodak,McMaster,Urban100')
ap.add_argument('--data_root', default=os.path.join(BTL, 'Restormer/Denoising/Datasets/test'))
ap.add_argument('--result_dir', required=True)
ap.add_argument('--precision', default='fp32', choices=['fp32', 'fp16'])
ap.add_argument('--oom_fallback', default=None, choices=[None, 'fp16'], help='retry an image that OOMs in fp32 in fp16')
ap.add_argument('--drunet_mode', default='onesplit', choices=['onesplit', 'full'], help='DRUNet: official 4-quadrant split | whole image')
ap.add_argument('--max_images', type=int, default=0, help='debug: only the first N images of every dataset')
ap.add_argument('--out_dir', default=os.environ.get('RUN_DIR'), help='per_image.csv + metrics.json (default $RUN_DIR)')
args = ap.parse_args()
assert args.out_dir, '--out_dir is required when $RUN_DIR is not set'
os.makedirs(args.out_dir, exist_ok=True)
sigmas = [int(s) for s in args.sigmas.split(',')]
dev = torch.device('cuda')
dpir_ssim = _import_dpir()[2]


def load_img(path):
    """uint8 RGB, same reader as Restormer/Denoising/utils.py (cv2, BGR -> RGB)."""
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)


def forward(net, x, precision):
    torch.cuda.synchronize()
    t = time.perf_counter()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=(precision == 'fp16')):
        y = net(x)
    y = y.float()
    torch.cuda.synchronize()
    return y, time.perf_counter() - t


def models_for(sigma):
    """(net, info) for this sigma; blind Restormer is loaded once, per-sigma models / DRUNet per sigma."""
    if args.model == 'restormer_blind':
        return build_denoiser('restormer_blind')
    if args.model == 'restormer_sigma':
        return build_denoiser('restormer_sigma', sigma=sigma)
    return build_denoiser('drunet', sigma=sigma, drunet_mode=args.drunet_mode)


# ---- complexity (params, GFLOPs for 1x3x256x256; 1 multiply-add = 1 FLOP) with the sigma-15 model ----
net, info = models_for(sigmas[0])
if args.model == 'drunet':
    net.mode = 'full'  # FLOPs of ONE forward of the U-Net, not of the 4 overlapping quadrants of the official inference
params_M, gflops_256 = complexity(net, 256)
if args.model == 'drunet':
    net.mode = args.drunet_mode
print(f'===> {args.model} | {info["weights"]} | params {params_M:.2f} M, {gflops_256:.2f} GFLOPs (256x256, +1 sigma-map channel for DRUNet)'
      f' | precision {args.precision} oom_fallback {args.oom_fallback}' + (f' drunet_mode {args.drunet_mode}' if args.model == 'drunet' else ''), flush=True)

flat = dict(model=args.model, weights=os.path.relpath(info['weights'], BTL), precision=args.precision,
            oom_fallback=args.oom_fallback or 'none', drunet_mode=args.drunet_mode if args.model == 'drunet' else 'n/a',
            params_M=round(params_M, 3), gflops_256=round(gflops_256, 2))
rows, n_fallback, warmed = [], 0, False
t_run = time.time()
for sigma in sigmas:
    if args.model != 'restormer_blind' or sigma == sigmas[0]:  # blind Restormer: ONE model for every sigma
        if sigma != sigmas[0]:  # (the first sigma's model was already built for the complexity count)
            net, info = models_for(sigma)
        net = net.to(dev).eval()
        print(f'===> sigma {sigma}: weights {info["weights"]}', flush=True)
        warmed = False
    for dataset in args.datasets.split(','):
        inp_dir = os.path.join(args.data_root, dataset)
        files = natsorted(glob(os.path.join(inp_dir, '*.png')) + glob(os.path.join(inp_dir, '*.tif')))
        if args.max_images:
            files = files[:args.max_images]
        if not files:
            print(f'===> {dataset}: no images in {inp_dir}, skipped', flush=True)
            continue
        out_dir = os.path.join(args.result_dir, dataset, str(sigma))
        os.makedirs(out_dir, exist_ok=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        fwd, loop, psnrs, ssims, ssims_d, nps = [], [], [], [], [], []
        for f in files:
            t_img = time.perf_counter()
            gt = load_img(f)
            img = np.float32(gt) / 255.
            np.random.seed(seed=0)  # for reproducibility (official protocol); reset for every image
            img += np.random.normal(0, sigma / 255., img.shape)
            noisy_psnr = float(20 * math.log10(255. / math.sqrt(np.mean((img * 255. - gt.astype(np.float64)) ** 2))))
            x = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(dev)
            if not warmed:  # untimed warm-up (CUDA kernels / cuDNN init), result discarded
                forward(net, x[..., :64, :64].contiguous(), args.precision)
                warmed = True
            prec, oom = args.precision, False
            try:
                y, dt = forward(net, x, prec)
            except torch.cuda.OutOfMemoryError:
                if not (args.oom_fallback and prec == 'fp32'):
                    raise
                oom = True  # retry OUTSIDE the except block: inside it the traceback still holds the failed forward's tensors
            if oom:
                torch.cuda.empty_cache()
                prec = args.oom_fallback
                n_fallback += 1
                print(f'  OOM in fp32 on {os.path.basename(f)} {tuple(gt.shape[:2])} -> retry in {prec}', flush=True)
                y, dt = forward(net, x, prec)
            pred = img_as_ubyte(torch.clamp(y, 0, 1).cpu().permute(0, 2, 3, 1).squeeze(0).numpy())
            stem = os.path.splitext(os.path.basename(f))[0]
            cv2.imwrite(os.path.join(out_dir, stem + '.png'), cv2.cvtColor(pred, cv2.COLOR_RGB2BGR))
            p, s, sd = psnr_matlab(pred, gt), ssim_skimage(gt, pred), float(dpir_ssim(pred, gt))
            loop.append(time.perf_counter() - t_img)
            fwd.append(dt)
            psnrs.append(p); ssims.append(s); ssims_d.append(sd); nps.append(noisy_psnr)
            rows.append(dict(dataset=dataset, sigma=sigma, name=stem, height=gt.shape[0], width=gt.shape[1], psnr=p,
                             ssim_skimage=s, ssim_dpir=sd, noisy_psnr=noisy_psnr, forward_s=dt, precision=prec))
            del x, y
        k = f'{dataset.lower()}_s{sigma}'
        flat.update({f'{k}_psnr': round(float(np.mean(psnrs)), 4), f'{k}_ssim': round(float(np.mean(ssims)), 5),
                     f'{k}_ssim_dpir': round(float(np.mean(ssims_d)), 5), f'{k}_noisy_psnr': round(float(np.mean(nps)), 3),
                     f'{k}_n': len(files), f'{k}_forward_s_per_image': round(float(np.mean(fwd)), 4),
                     f'{k}_s_per_image': round(float(np.mean(loop)), 4),
                     f'{k}_peak_vram_torch_alloc_mib': round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)})
        print(f'  {dataset:9s} sigma {sigma:2d}: {len(files):3d} imgs  PSNR {np.mean(psnrs):.3f}  SSIM {np.mean(ssims):.4f}'
              f' (dpir {np.mean(ssims_d):.4f})  noisy {np.mean(nps):.2f} dB  fwd {np.mean(fwd):.3f} s  peak {flat[k + "_peak_vram_torch_alloc_mib"]:.0f} MiB', flush=True)

flat['n_fp16_fallback'] = n_fallback
flat['total_s'] = round(time.time() - t_run, 1)
cols = list(rows[0])
with open(os.path.join(args.out_dir, 'per_image.csv'), 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)
json.dump(flat, open(os.path.join(args.out_dir, 'metrics.json'), 'w'), indent=2)
print('wrote', os.path.join(args.out_dir, 'metrics.json'), flush=True)
