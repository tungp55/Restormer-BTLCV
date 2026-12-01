### Whole GoPro test set (1111 images)

| Model | Inference | Precision | PSNR (dB) | SSIM (b) | Params (M) | GFLOPs @256² | est. GFLOPs/image | s/image |
|---|---|---|---|---|---|---|---|---|
| Restormer | full | fp16 | 32.918 | 0.9611 | 26.13 | 154.88 | 2178 | 1.41 |
| Restormer | tile720 | fp32 | 33.228 | 0.9633 | 26.13 | 154.88 | 2450 | 2.99 |
| Restormer | tile384 | fp32 | 33.641 | 0.9661 | 26.13 | 154.88 | 4182 | 4.67 |
| MPRNet | full | fp16 | 32.658 | 0.9589 | 20.13 | 759.41 | 10679 | 1.87 |
| NAFNet + TLC | full | fp16 | 33.710 | 0.9668 | 67.89 | 63.05 | 887 | 0.66 |

### 112-image subset of E05 (all models; PSNR is ~0.1 dB lower than on 1111 for the same model)

| Model | Inference | Precision | PSNR (dB) | SSIM (b) | Params (M) | GFLOPs @256² | est. GFLOPs/image | s/image |
|---|---|---|---|---|---|---|---|---|
| Restormer | full | fp16 | 32.828 | 0.9602 | 26.13 | 154.88 | 2178 | 1.40 |
| Restormer | tile720 | fp32 | 33.115 | 0.9618 | 26.13 | 154.88 | 2450 | 3.00 |
| Restormer | tile384 | fp32 | 33.504 | 0.9642 | 26.13 | 154.88 | 4182 | 4.75 |
| MPRNet | full | fp16 | 32.512 | 0.9567 | 20.13 | 759.41 | 10679 | 1.87 |
| MPRNet | tile720 | fp16 | 32.812 | 0.9586 | 20.13 | 759.41 | 12014 | 2.08 |
| MPRNet | tile384 | fp16 | 33.053 | 0.9606 | 20.13 | 759.41 | 20504 | 3.27 |
| NAFNet no TLC | full | fp16 | 32.999 | 0.9617 | 67.89 | 63.05 | 887 | 0.54 |
| NAFNet no TLC | tile720 | fp16 | 33.254 | 0.9632 | 67.89 | 63.05 | 997 | 0.53 |
| NAFNet no TLC | tile384 | fp16 | 33.517 | 0.9646 | 67.89 | 63.05 | 1702 | 0.75 |
| NAFNet + TLC | full | fp32 | 33.547 | 0.9649 | 67.89 | 63.05 | 887 | 0.83 |
| small E11 seed 100 | full | fp16 | 27.322 | 0.8951 | 3.81 | 21.65 | 304 | 0.39 |
| small E11 seed 200 | full | fp16 | 27.474 | 0.8971 | 3.81 | 21.65 | 304 | 0.39 |
| small E12 (+FFT loss) | full | fp16 | 27.401 | 0.8955 | 3.81 | 21.65 | 304 | 0.39 |
| small E13 (plain FFN) | full | fp16 | 27.068 | 0.8890 | 3.12 | 17.13 | 241 | 0.33 |
| small E14 (no dwconv) | full | fp16 | 27.307 | 0.8943 | 3.76 | 21.01 | 295 | 0.37 |
| small E11 seed 100 | tile384 | fp32 | 27.970 | 0.9033 | 3.81 | 21.65 | 585 | 1.28 |
| small E11 seed 200 | tile384 | fp32 | 28.177 | 0.9061 | 3.81 | 21.65 | 585 | 1.28 |
| small E12 (+FFT loss) | tile384 | fp32 | 28.107 | 0.9045 | 3.81 | 21.65 | 585 | 1.28 |
| small E13 (plain FFN) | tile384 | fp32 | 27.591 | 0.8960 | 3.12 | 17.13 | 463 | 0.98 |
| small E14 (no dwconv) | tile384 | fp32 | 27.944 | 0.9023 | 3.76 | 21.01 | 567 | 1.17 |

Tile variants: overlap 64 (`tile720` = 2 windows, `tile384` = 12 windows per 1280x720 image); `full` = one forward pass on the whole image.
Params and GFLOPs @256x256 come from E07b / P3 `metrics.json`; est. GFLOPs/image is derived (gflops_256 x processed pixels / 256²).
Time is the image loop on a shared laptop GPU, runs on different days and precisions: indicative only. Small models: 20k iterations of training only.
