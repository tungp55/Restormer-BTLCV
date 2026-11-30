| Run | PSNR tile 384/64 (dB) | SSIM | PSNR full-frame (dB, main table) | tile - full-frame | Δ vs E11 mean, tile (dB) | Δ vs E11 mean, full-frame (dB) |
|---|---|---|---|---|---|---|
| E11 seed 100 | 27.970 | 0.9033 | 27.322 | +0.648 | -0.103 | -0.076 |
| E11 seed 200 | 28.177 | 0.9061 | 27.474 | +0.703 | +0.103 | +0.076 |
| E12 L1 + 0.1 FFT | 28.107 | 0.9045 | 27.401 | +0.706 | +0.033 | +0.002 |
| E13 plain FFN | 27.591 | 0.8960 | 27.068 | +0.522 | -0.483 | -0.330 |
| E14 MDTA no dwconv | 27.944 | 0.9023 | 27.307 | +0.637 | -0.129 | -0.091 |

E11 seed gap under tile 384/64: 0.207 dB (full-frame: 0.152 dB); 1-sigma of a single-run delta: 0.179 dB.
