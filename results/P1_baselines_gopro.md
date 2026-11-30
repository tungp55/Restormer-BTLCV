| Model | Protocol | PSNR (dB) | SSIM (b) basicsr 3D | SSIM (a) skimage | Published PSNR / SSIM | Params (M) | GFLOPs @256² | s/img | VRAM torch (GiB) | VRAM nvidia-smi (MiB) |
|---|---|---|---|---|---|---|---|---|---|---|
| Restormer | full-frame, fp16 | **32.918** | 0.9611 | 0.9398 | 32.92 / 0.961 | 26.13 | 154.9 | 1.41 | 4.21 | 5854 |
| Restormer | tiled 720/64, fp32 | **33.228** | 0.9633 | 0.9430 | 32.92 / 0.961 | 26.13 | 154.9 | 2.99 | 4.48 | 6368 |
| MPRNet | full-frame, fp16 | **32.658** | 0.9589 | 0.9362 | 32.66 / 0.959 | 20.13 | 759.4 | 1.87 | 4.26 | 5359 |
| NAFNet-w64 (TLC) | full-frame, fp16, TLC | **33.710** | 0.9668 | 0.9473 | 33.69 / 0.967 | 67.89 | 63.0 | 0.66 | 2.04 | 2613 |
| (blurry input) | | 25.640 | | | | | | | | |
