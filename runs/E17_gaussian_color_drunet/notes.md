# E17_gaussian_color_drunet

## Mục đích
**Baseline CNN** cho khử nhiễu Gaussian ảnh màu: **DRUNet-color** (Zhang et al., "Plug-and-Play Image Restoration with Deep Denoiser Prior", TPAMI 2021): U-Net với ResBlock (4 tầng 64/128/256/512, 32,641 M tham số), **nhận thêm noise level map** (kênh σ/255).
Đây là CNN mạnh nhất trong Bảng 5 của paper Restormer (hàng ngay trên Restormer, cùng super-row "single model"), được train với σ ∈ [0, 50] (README của DPIR xác nhận; cùng dải với Restormer blind) và, theo paper DRUNet (không kiểm lại trong repo), trên cùng họ dữ liệu (BSD400 + DIV2K + Flickr2K + WED). Cùng ảnh, nhiễu, seed và metric với E16.
Tổng hợp: `docs/13_denoising.md`, `results/P5_denoising.{csv,md}`.

## Cài đặt
- Code: `baselines/DPIR` = `cszn/DPIR` @ `15bca3fcc1f3cc51a1f99ccf027691e278c19354` (repo chính thức của DRUNet, không sửa); checkpoint `model_zoo/drunet_color.pth` (130 579 305 B, SHA-256 `479abe3c...`) từ release `v1.0` của `cszn/KAIR`
  (xem `baselines/README.md`). Nạp bằng `scripts/denoise_models.py` (`UNetRes(in_nc=4, out_nc=3, nc=[64,128,256,512], nb=4, act_mode='R', downsample_mode='strideconv', upsample_mode='convtranspose')`, `strict=True`).
- **Giao thức = `DPIR/main_dpir_denoising.py`**: cùng nhiễu (`np.random.seed(0)`, `+= N(0, σ/255)`, không clip) và model được báo **σ đúng bằng σ của nhiễu** (`noise_level_model = noise_level_img`); suy luận `utils_model.test_onesplit(refield=64)`
  (4 góc phần tư chồng lấn, mỗi góc là bội của 64 px; vì thế không cần pad), fp32. PSNR/SSIM như E16 (ta tính lại từ ảnh uint8; SSIM skimage trùng `calculate_ssim` của DPIR đến 4 chữ số).
- Params / GFLOPs @256²: 32,641 M / 138,78 GFLOPs (đếm một lần forward của U-Net 4 kênh vào, không tính 4 góc phần tư của `onesplit`).
- Lệnh (xem `command.sh`): `scripts/run.sh -n "..." -s 0 E17_gaussian_color_drunet -- env MODEL=drunet DRUNET_MODE=onesplit bash scripts/p5_denoise_eval.sh`. Ảnh output: `baselines/results/E17_gaussian_color_drunet/2026-12-01_08-23-56/`.

## Nhận xét qua các lần chạy
- **2026-12-01_08-23-56 (ok, valid=yes, 480 s):** 210 ảnh × 3 σ; toàn bộ fp32, không OOM (VRAM đỉnh 0,7 GiB ở Urban100).

| PSNR (dB) ours / công bố (Bảng 5 paper Restormer, hàng DRUNet) | σ=15 | σ=25 | σ=50 |
|---|---|---|---|
| CBSD68 | 34.304 / 34.30 | 31.692 / 31.69 | 28.508 / 28.51 |
| Kodak24 | 35.312 / 35.31 | 32.895 / 32.89 | 29.869 / 29.86 |
| McMaster | 35.406 / 35.40 | 33.146 / 33.14 | 30.082 / 30.08 |
| Urban100 | 34.827 / 34.81 | 32.610 / 32.60 | 29.612 / 29.61 |

  **12/12 ô khớp số công bố trong ≤ 0,017 dB** (lớn nhất: Urban100 σ=15, +0,017; còn lại ≤ 0,009), tức tái lập được baseline. SSIM (skimage): CBSD68 0.9344 / 0.8926 / 0.8103; Kodak 0.9292 / 0.8917 / 0.8208; McMaster 0.9324 / 0.9030 / 0.8457; Urban100 0.9505 / 0.9283 / 0.8835.
- Thời gian forward (fp32): CBSD68 0,077 s, McMaster 0,106 s, Kodak 0,249 s, Urban100 0,44 s mỗi ảnh, tức **~4-6× nhanh hơn Restormer (E16, cùng fp32; Urban100 không so được vì E16 trộn fp16)** dù GFLOPs gần bằng nhau (138,8 so với 154,9) và nhiều tham số hơn (32,6 M so với 26,1 M); VRAM đỉnh 0,2-0,7 GiB so với 1,5-6,5 GiB.
- Chạy cả ảnh một lần (E17b) **không** thay thế được `onesplit` một cách vô hại: xem E17b và `docs/13_denoising.md`.
