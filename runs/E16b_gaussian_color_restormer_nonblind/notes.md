# E16b_gaussian_color_restormer_nonblind

## Mục đích
**Restormer non-blind**: một checkpoint riêng cho mỗi mức nhiễu (`gaussian_color_denoising_sigma{15,25,50}.pth`, mỗi cái train với σ cố định; SHA-256 `5841e0d2...`, `8ecc333d...`, `5dad2b7f...`), cùng dữ liệu, nhiễu, seed và metric với E16.
Đối chiếu với super-row dưới ("a separate model for each noise level") của Bảng 5 trong paper. Cùng kiến trúc (26,112 M tham số, 154,88 GFLOPs) nên chi phí suy luận như E16; chỉ khác trọng số.

## Cài đặt
- `scripts/test_gaussian_denoise.py --model restormer_sigma` (qua `scripts/p5_denoise_eval.sh`, `MODEL=restormer_sigma OOM_FALLBACK=fp16`): với mỗi σ nạp checkpoint tương ứng (`strict=True`), mọi thứ khác như E16 (xem `runs/E16_*/notes.md`, `docs/13_denoising.md` mục 13.3).
- Lỗi của script gốc cần biết: `test_gaussian_color_denoising.py --model_type non_blind --sigmas 15,25,50` **không chạy được** (tên YAML được ghép từ cả chuỗi `--sigmas`: `GaussianColorDenoising_RestormerSigma15,25,50.yml` không tồn tại, trái với README của Restormer);
  chỉ chạy được với **một σ mỗi lần**. Wrapper của ta không bị giới hạn này (cấu hình mạng của 3 YAML giống hệt nhau, đã kiểm tra bằng `diff`). Urban100: như E16, ảnh không vừa fp32 → fp16 (157 lượt trên 300).
- Ảnh output: `Restormer/Denoising/results/E16b_gaussian_color_restormer_nonblind/2026-12-01_08-04-38/`.

## Nhận xét qua các lần chạy
- **2026-12-01_08-04-38 (ok, valid=yes, 1157 s):**

| PSNR (dB) ours / paper | σ=15 | σ=25 | σ=50 |
|---|---|---|---|
| CBSD68 | 34.403 / 34.40 | 31.787 / 31.79 | 28.599 / 28.60 |
| Kodak24 | 35.474 / 35.47 | 33.044 / 33.04 | 30.010 / 30.01 |
| McMaster | 35.606 / 35.61 | 33.345 / 33.34 | 30.296 / 30.30 |
| Urban100 | 35.135 / 35.13 | 32.956 / 32.96 | 30.023 / 30.02 |

  **12/12 ô khớp số công bố trong ±0,005 dB** (sai số làm tròn). Non-blind hơn blind (E16) rất ít: +0.00 đến +0.08 dB (xem `results/P5_paired_tests.csv`); lớn nhất ở Urban100 σ=15 (+0.079) và McMaster σ=15 (+0.055), gần như bằng 0 ở σ=50
  (Urban100 +0.007, CBSD68 +0.004). Nghĩa là biết trước σ gần như không giúp Restormer: model blind đã ước lượng mức nhiễu từ ảnh.
