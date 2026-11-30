### E08 / E08b: Restormer tile sweep without overlap (112 images, fp32; full-frame fp16 = 32.828 dB)

| Tile | Layout | Windows | Pixels averaged | Mean coverage | PSNR (dB) | SSIM (b) | Delta vs full-frame [95% CI] | s/img |
|---|---|---|---|---|---|---|---|---|
| 256 | E05: overlap 32, shift | 24 | 52.0% | 1.71x | 33.493 | 0.9641 | +0.665 [+0.462, +0.869] | 3.98 |
| 256 | E08: overlap 0, shift | 15 | 6.7% | 1.07x | 33.273 | 0.9628 | +0.445 [+0.251, +0.639] | 2.48 |
| 256 | E08b: overlap 0, partial (disjoint) | 15 | 0.0% | 1.00x | 33.163 | 0.9620 | +0.336 [+0.147, +0.524] | 2.32 |
| 384 | E05: overlap 64, shift | 12 | 62.7% | 1.92x | 33.504 | 0.9642 | +0.676 [+0.511, +0.842] | 4.75 |
| 384 | E08: overlap 0, shift | 8 | 25.3% | 1.28x | 33.416 | 0.9638 | +0.589 [+0.426, +0.751] | 3.14 |
| 384 | E08b: overlap 0, partial (disjoint) | 8 | 0.0% | 1.00x | 33.293 | 0.9630 | +0.465 [+0.299, +0.632] | 2.45 |
| 512 | E05: overlap 64, shift | 6 | 53.8% | 1.71x | 33.416 | 0.9640 | +0.588 [+0.449, +0.728] | 4.33 |
| 512 | E08: overlap 0, shift | 6 | 53.8% | 1.71x | 33.360 | 0.9637 | +0.533 [+0.398, +0.667] | 4.28 |
| 512 | E08b: overlap 0, partial (disjoint) | 6 | 0.0% | 1.00x | 33.226 | 0.9625 | +0.398 [+0.229, +0.566] | 2.50 |
| 720 | E05: overlap 64, shift | 2 | 12.5% | 1.12x | 33.115 | 0.9618 | +0.287 [+0.179, +0.395] | 3.00 |
| 720 | E08: overlap 0, shift | 2 | 12.5% | 1.12x | 33.115 | 0.9618 | +0.287 [+0.179, +0.395] | 2.99 |
| 720 | E08b: overlap 0, partial (disjoint) | 2 | 0.0% | 1.00x | 33.042 | 0.9612 | +0.214 [+0.101, +0.328] | 2.64 |

### Decomposition of the tiling gain (paired, d in dB, 95% CI)

| Tile | Total: E05 overlapped - full-frame | Window size: disjoint - full-frame | Averaging: E05 - disjoint | Share of gain from window size |
|---|---|---|---|---|
| 256 | +0.665 [+0.462, +0.869] | +0.336 [+0.147, +0.524] | +0.330 [+0.285, +0.374] | 50% |
| 384 | +0.676 [+0.511, +0.842] | +0.465 [+0.299, +0.632] | +0.211 [+0.159, +0.263] | 69% |
| 512 | +0.588 [+0.449, +0.728] | +0.398 [+0.229, +0.566] | +0.191 [+0.112, +0.269] | 68% |
| 720 | +0.287 [+0.179, +0.395] | +0.214 [+0.101, +0.328] | +0.073 [+0.052, +0.093] | 75% |

### E08b: pooled PSNR gain over full-frame by distance to the nearest seam of the disjoint tiling (dB)

| Tile | Distance to seam (px) | Pixels | Disjoint - full-frame | Overlapped (E05) - full-frame | Overlapped - disjoint |
|---|---|---|---|---|---|
| 256 | 0-8 | 9.2% | -1.594 | +0.357 | +1.951 |
| 256 | 8-16 | 8.8% | -0.483 | +0.333 | +0.816 |
| 256 | 16-32 | 16.2% | -0.076 | +0.312 | +0.388 |
| 256 | 32-64 | 27.1% | +0.387 | +0.462 | +0.075 |
| 256 | >=64 | 38.7% | +0.827 | +0.785 | -0.042 |
| 384 | 0-8 | 5.9% | -1.363 | +0.660 | +2.022 |
| 384 | 8-16 | 5.7% | -0.269 | +0.609 | +0.878 |
| 384 | 16-32 | 10.9% | +0.137 | +0.605 | +0.467 |
| 384 | 32-64 | 19.9% | +0.408 | +0.561 | +0.152 |
| 384 | >=64 | 57.6% | +0.660 | +0.558 | -0.102 |
| 512 | 0-8 | 4.7% | -1.620 | +0.593 | +2.213 |
| 512 | 8-16 | 4.6% | -0.503 | +0.677 | +1.180 |
| 512 | 16-32 | 8.8% | +0.033 | +0.658 | +0.625 |
| 512 | 32-64 | 16.2% | +0.415 | +0.642 | +0.226 |
| 512 | >=64 | 65.8% | +0.526 | +0.525 | -0.001 |
| 720 | 0-8 | 1.2% | -2.406 | -0.116 | +2.290 |
| 720 | 8-16 | 1.2% | -1.286 | -0.053 | +1.232 |
| 720 | 16-32 | 2.5% | -0.797 | -0.047 | +0.750 |
| 720 | 32-64 | 5.0% | -0.532 | +0.034 | +0.565 |
| 720 | >=64 | 90.0% | +0.195 | +0.194 | -0.001 |

### E09: Restormer tile 384/64 on all test images (mean PSNR dB / SSIM (b))

| Config | 1111 images | 999 images (held out from the choice of 384) | 112 images (E05 subset) |
|---|---|---|---|
| E09 Restormer tile 384/64, fp32 | **33.641** / 0.9661 | 33.656 / 0.9663 | 33.504 / 0.9642 |
| E04 Restormer full-frame, fp16 | **32.918** / 0.9611 | 32.928 / 0.9612 | 32.828 / 0.9602 |
| E03 Restormer tile 720/64, fp32 | **33.228** / 0.9633 | 33.240 / 0.9634 | 33.115 / 0.9618 |
| E07 NAFNet + TLC, full-frame, fp16 | **33.710** / 0.9668 | 33.728 / 0.9670 | 33.547 / 0.9649 |

| Paired d = A - B | Images | mean d (dB) [95% CI] | median | A better | t-test p | Wilcoxon p | d_z |
|---|---|---|---|---|---|---|---|
| E09 - E04 full-frame fp16 | 1111 (all) | +0.723 [+0.670, +0.776] | +0.481 | 1054/1111 (94.9%) | 5.3e-122 | 3.9e-162 | 0.80 |
| E09 - E04 full-frame fp16 | 999 (not used to choose tile 384) | +0.728 [+0.672, +0.784] | +0.495 | 947/999 (94.8%) | 9.8e-111 | 1.8e-146 | 0.81 |
| E09 - E04 full-frame fp16 | 112 (E05 subset, used to choose it) | +0.676 [+0.511, +0.842] | +0.425 | 107/112 (95.5%) | 8.4e-13 | 1.9e-17 | 0.76 |
| E09 - E03 tile 720/64 | 1111 (all) | +0.413 [+0.377, +0.449] | +0.240 | 1045/1111 (94.1%) | 2.8e-92 | 1e-155 | 0.67 |
| E09 - E03 tile 720/64 | 999 (not used to choose tile 384) | +0.416 [+0.377, +0.455] | +0.242 | 938/999 (93.9%) | 5.3e-81 | 3.2e-140 | 0.66 |
| E09 - E03 tile 720/64 | 112 (E05 subset, used to choose it) | +0.389 [+0.301, +0.478] | +0.232 | 107/112 (95.5%) | 3.1e-14 | 3e-17 | 0.82 |
| E07 NAFNet+TLC - E09 | 1111 (all) | +0.069 [+0.042, +0.097] | +0.024 | 609/1111 (54.8%) | 7.8e-07 | 1.5e-07 | 0.15 |
| E07 NAFNet+TLC - E09 | 999 (not used to choose tile 384) | +0.072 [+0.042, +0.102] | +0.026 | 551/999 (55.2%) | 2.2e-06 | 2.7e-07 | 0.15 |
| E07 NAFNet+TLC - E09 | 112 (E05 subset, used to choose it) | +0.043 [-0.013, +0.099] | +0.002 | 58/112 (51.8%) | 0.13 | 0.26 | 0.14 |

Per sequence (E09 - E04, mean dB): 11/11 sequences positive; min +0.078 (GOPR0396_11_00), max +1.456 (GOPR0854_11_00).

### E10: tiling for the baselines (112 images; full-frame fp16 reference of each model)

| Model | Setting | Precision | PSNR (dB) | SSIM (b) | Delta vs full-frame [95% CI] | Images better | t-test p | s/img |
|---|---|---|---|---|---|---|---|---|
| Restormer | full-frame | fp16 | 32.828 | 0.9602 |  |  |  | 1.40 |
| Restormer | tile 384/64 | fp32 | 33.504 | 0.9642 | +0.676 [+0.511, +0.842] | 107/112 | 8.4e-13 | 4.75 |
| Restormer | tile 720/64 | fp32 | 33.115 | 0.9618 | +0.287 [+0.179, +0.395] | 103/112 | 6.9e-07 | 3.00 |
| NAFNet (no TLC) | full-frame | fp16 | 32.999 | 0.9617 |  |  |  | 0.54 |
| NAFNet (no TLC) | tile 384/64 | fp16 | 33.517 | 0.9646 | +0.519 [+0.372, +0.665] | 98/112 | 2e-10 | 0.75 |
| NAFNet (no TLC) | tile 720/64 | fp16 | 33.254 | 0.9632 | +0.256 [+0.186, +0.326] | 101/112 | 6.7e-11 | 0.53 |
| MPRNet | full-frame | fp16 | 32.512 | 0.9567 |  |  |  | 1.87 |
| MPRNet | tile 384/64 | fp16 | 33.053 | 0.9606 | +0.541 [+0.402, +0.680] | 101/112 | 5.5e-12 | 3.27 |
| MPRNet | tile 720/64 | fp16 | 32.812 | 0.9586 | +0.300 [+0.228, +0.373] | 102/112 | 4.8e-13 | 2.08 |

| Gain of Restormer minus gain of the baseline (paired over images) | mean [95% CI] | Restormer gain larger on |
|---|---|---|
| tile 384/64: Restormer - NAFNet (no TLC) | +0.158 [+0.099, +0.216] | 91/112 |
| tile 720/64: Restormer - NAFNet (no TLC) | +0.031 [-0.048, +0.111] | 83/112 |
| tile 384/64: Restormer - MPRNet | +0.136 [+0.007, +0.264] | 79/112 |
| tile 720/64: Restormer - MPRNet | -0.013 [-0.100, +0.073] | 59/112 |

NAFNet without TLC at tile 384/64 minus NAFNet + TLC full-frame (E07 on the 112 images): -0.030 [-0.060, -0.000] dB.

Consistency checks:

- E08 tile 720/0 vs E05 tile 720/64 (identical windows: y = 0, x = 0 / 560): max |dPSNR| = 0.000000 dB
- E09 restricted to the 112-image subset vs E05 tile 384/64 fp32 (same config): max |dPSNR| = 0.000000 dB
- E09 - E03 on 1111 images: +0.4130 dB (E03 = tile 720/64 fp32, E04 = full-frame fp16)
- E10 MPRNet full-frame (subset run) vs E06 (1111-image run) on the subset: max |dPSNR| = 0.000000 dB
