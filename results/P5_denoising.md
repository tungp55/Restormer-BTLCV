### Main table: PSNR (dB) / SSIM, ours vs published (Restormer paper Table 5)

| Dataset | sigma | Noisy | DRUNet ours | DRUNet pub. | Restormer blind ours | pub. | Restormer non-blind ours | pub. | Rest.blind - DRUNet (ours) | (published) |
|---|---|---|---|---|---|---|---|---|---|---|
| CBSD68 (68) | 15 | 24.62 | 34.30 / 0.9344 | 34.30 | **34.39** / 0.9354 | 34.39 | 34.40 / 0.9355 | 34.40 | +0.08 | +0.09 |
| CBSD68 (68) | 25 | 20.18 | 31.69 / 0.8926 | 31.69 | **31.78** / 0.8941 | 31.78 | 31.79 / 0.8943 | 31.79 | +0.08 | +0.09 |
| CBSD68 (68) | 50 | 14.16 | 28.51 / 0.8103 | 28.51 | **28.59** / 0.8131 | 28.59 | 28.60 / 0.8130 | 28.60 | +0.09 | +0.08 |
| Kodak (24) | 15 | 24.61 | 35.31 / 0.9292 | 35.31 | **35.44** / 0.9304 | 35.44 | 35.47 / 0.9308 | 35.47 | +0.13 | +0.13 |
| Kodak (24) | 25 | 20.17 | 32.89 / 0.8917 | 32.89 | **33.02** / 0.8936 | 33.02 | 33.04 / 0.8940 | 33.04 | +0.13 | +0.13 |
| Kodak (24) | 50 | 14.15 | 29.87 / 0.8208 | 29.86 | **30.00** / 0.8235 | 30.00 | 30.01 / 0.8237 | 30.01 | +0.13 | +0.14 |
| McMaster (18) | 15 | 24.61 | 35.41 / 0.9324 | 35.40 | **35.55** / 0.9339 | 35.55 | 35.61 / 0.9347 | 35.61 | +0.15 | +0.15 |
| McMaster (18) | 25 | 20.18 | 33.15 / 0.9030 | 33.14 | **33.31** / 0.9057 | 33.31 | 33.34 / 0.9062 | 33.34 | +0.17 | +0.17 |
| McMaster (18) | 50 | 14.15 | 30.08 / 0.8457 | 30.08 | **30.29** / 0.8516 | 30.29 | 30.30 / 0.8517 | 30.30 | +0.20 | +0.21 |
| Urban100 (100) | 15 | 24.61 | 34.83 / 0.9505 | 34.81 | **35.06** / 0.9519 | 35.06 | 35.13 / 0.9525 | 35.13 | +0.23 | +0.25 |
| Urban100 (100) | 25 | 20.18 | 32.61 / 0.9283 | 32.60 | **32.91** / 0.9308 | 32.91 | 32.96 / 0.9313 | 32.96 | +0.30 | +0.31 |
| Urban100 (100) | 50 | 14.15 | 29.61 / 0.8835 | 29.61 | **30.02** / 0.8894 | 30.02 | 30.02 / 0.8898 | 30.02 | +0.40 | +0.41 |

### Max / mean |ours - published| (dB)

| Model | mean abs | max abs | worst cell |
|---|---|---|---|
| DRUNet | 0.006 | 0.017 | Urban100 sigma 15 (+0.017) |
| Restormer blind | 0.003 | 0.005 | CBSD68 sigma 25 (-0.005) |
| Restormer non-blind | 0.003 | 0.005 | McMaster sigma 25 (+0.005) |

### Complexity and speed (RTX 4060 Laptop 8 GB, one image at a time; params / GFLOPs for 1x3x256x256, 1 multiply-add = 1 FLOP)

| Model | Params (M) | GFLOPs @256 | CBSD68 fwd s/img | Kodak fwd s/img | McMaster fwd s/img | Urban100 fwd s/img |
|---|---|---|---|---|---|---|
| DRUNet | 32.64 | 138.8 | 0.076 | 0.250 | 0.108 | 0.441 |
| Restormer blind | 26.11 | 154.9 | 0.388 | 0.976 | 0.622 | 1.433 |
| Restormer non-blind | 26.11 | 154.9 | 0.382 | 0.965 | 0.619 | 1.428 |
| Restormer blind, fp16 (E16c, all images fp16) | 26.11 | 154.9 | 0.181 | 0.464 | 0.300 | 0.966 |

(forward s/img = mean over the 3 sigmas; image sizes differ: CBSD68 481x321, Kodak 768x512, McMaster 500x500, Urban100 0.58-1.23 Mpixel, mostly 1024 on the long side. DRUNet and Restormer rows are fp32, EXCEPT Restormer on Urban100 where 51/100 images ran in fp16 (do not compare that cell); the E16c row is fp16 for every image. Peak VRAM (torch allocated, MiB), fp32: DRUNet 215 / 354 / 230 / 689; Restormer blind 1496 / 3512 / 2306 / 6625 (CBSD68 / Kodak / McMaster / Urban100).)

### Checks (same images, same noise)

| Check | Dataset | sigma | PSNR A | PSNR B | A - B |
|---|---|---|---|---|---|
| Restormer blind, fp16 - Restormer blind | CBSD68 | 15 | 34.386 | 34.386 | -0.000 |
| Restormer blind, fp16 - Restormer blind | CBSD68 | 25 | 31.775 | 31.775 | -0.000 |
| Restormer blind, fp16 - Restormer blind | CBSD68 | 50 | 28.595 | 28.595 | -0.000 |
| Restormer blind, fp16 - Restormer blind | Kodak | 15 | 35.439 | 35.440 | -0.000 |
| Restormer blind, fp16 - Restormer blind | Kodak | 25 | 33.023 | 33.023 | -0.000 |
| Restormer blind, fp16 - Restormer blind | Kodak | 50 | 30.001 | 30.002 | -0.000 |
| Restormer blind, fp16 - Restormer blind | McMaster | 15 | 35.551 | 35.551 | -0.000 |
| Restormer blind, fp16 - Restormer blind | McMaster | 25 | 33.311 | 33.311 | -0.000 |
| Restormer blind, fp16 - Restormer blind | McMaster | 50 | 30.287 | 30.287 | -0.000 |
| Restormer blind, fp16 - Restormer blind | Urban100 | 15 | 35.056 | 35.056 | -0.000 |
| Restormer blind, fp16 - Restormer blind | Urban100 | 25 | 32.906 | 32.906 | -0.000 |
| Restormer blind, fp16 - Restormer blind | Urban100 | 50 | 30.016 | 30.016 | +0.000 |
| DRUNet, whole image - DRUNet | CBSD68 | 15 | 34.199 | 34.304 | -0.105 |
| DRUNet, whole image - DRUNet | CBSD68 | 25 | 31.520 | 31.692 | -0.172 |
| DRUNet, whole image - DRUNet | CBSD68 | 50 | 28.178 | 28.508 | -0.330 |
| DRUNet, whole image - DRUNet | Kodak | 15 | 35.312 | 35.312 | -0.000 |
| DRUNet, whole image - DRUNet | Kodak | 25 | 32.895 | 32.895 | -0.000 |
| DRUNet, whole image - DRUNet | Kodak | 50 | 29.869 | 29.869 | +0.000 |
| DRUNet, whole image - DRUNet | McMaster | 15 | 35.342 | 35.406 | -0.064 |
| DRUNet, whole image - DRUNet | McMaster | 25 | 33.038 | 33.146 | -0.108 |
| DRUNet, whole image - DRUNet | McMaster | 50 | 29.872 | 30.082 | -0.211 |
| DRUNet, whole image - DRUNet | Urban100 | 15 | 34.822 | 34.827 | -0.005 |
| DRUNet, whole image - DRUNet | Urban100 | 25 | 32.602 | 32.610 | -0.009 |
| DRUNet, whole image - DRUNet | Urban100 | 50 | 29.595 | 29.612 | -0.017 |

### Kodak24: original 768x512 (table above) vs 500x500 centre crop of the cszn/FFDNet repo (E18 / E18b)

| Model | sigma | original (ours) | crop (ours) | crop - original | published (original) |
|---|---|---|---|---|---|
| DRUNet | 15 | 35.312 | 35.192 | -0.120 | 35.31 |
| DRUNet | 25 | 32.895 | 32.776 | -0.119 | 32.89 |
| DRUNet | 50 | 29.869 | 29.720 | -0.149 | 29.86 |
| Restormer blind | 15 | 35.440 | 35.324 | -0.116 | 35.44 |
| Restormer blind | 25 | 33.023 | 32.909 | -0.114 | 33.02 |
| Restormer blind | 50 | 30.002 | 29.861 | -0.140 | 30.00 |

### DRUNet whole image (E17b) - official split (E17), PSNR per image, by padding need (replicate pad to a multiple of 8)

| sigma | H,W both multiples of 8: n, mean (min..max) | otherwise (padding needed): n, mean (min..max) |
|---|---|---|
| 15 | 99, -0.0001 (-0.002..+0.001) | 111, -0.0791 (-0.680..-0.001) |
| 25 | 99, -0.0003 (-0.001..+0.001) | 111, -0.1306 (-1.182..-0.003) |
| 50 | 99, -0.0001 (-0.002..+0.003) | 111, -0.2514 (-2.041..-0.005) |
