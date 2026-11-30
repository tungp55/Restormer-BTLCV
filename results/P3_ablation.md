| Run | PSNR (dB) | SSIM | Params (M) | GFLOPs@256 | Δ vs E11 mean (dB) | Δ vs E11 seed 100, paired 95% CI (dB) | above seed noise? |
|---|---|---|---|---|---|---|---|
| E11 seed 100 | 27.322 | 0.8951 | 3.813 | 21.65 | -0.076 |  |  |
| E11 seed 200 | 27.474 | 0.8971 | 3.813 | 21.65 | +0.076 | +0.152 [+0.114, +0.189] |  |
| E12 L1 + 0.1 FFT | 27.401 | 0.8955 | 3.813 | 21.65 | +0.002 | +0.078 [+0.033, +0.123] | no |
| E13 plain FFN | 27.068 | 0.8890 | 3.121 (-18.1%) | 17.13 | -0.330 | -0.254 [-0.307, -0.201] | yes |
| E14 MDTA no dwconv | 27.307 | 0.8943 | 3.763 (-1.3%) | 21.01 | -0.091 | -0.015 [-0.046, +0.016] | no |

E11 seed spread: |a - b| = 0.152 dB (s = 0.107 dB, 1 degree of freedom); 1-sigma noise of a single-run delta vs the 2-seed mean: 0.131 dB; 'above seed noise' = |delta| > 0.263 dB.
