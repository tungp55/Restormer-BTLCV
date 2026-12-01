# E16c_gaussian_color_restormer_blind_fp16

## Mục đích
Kiểm tra rằng **fp16 autocast không làm lệch kết quả Restormer blind**: chạy lại E16 với **mọi** ảnh ở fp16 (`PRECISION=fp16`, trọng số vẫn fp32). Cần vì ở E16/E16b, **51/100 ảnh Urban100 không vừa GPU 8 GB ở fp32** và phải chạy lại ở fp16.
Cùng lập luận với E04/E07d (deblurring). Đồng thời cho thời gian và VRAM của chế độ fp16.

## Cài đặt
- Giống E16 (`scripts/p5_denoise_eval.sh`, `MODEL=restormer_blind PRECISION=fp16`, không `OOM_FALLBACK`), ảnh output: `Restormer/Denoising/results/E16c_gaussian_color_restormer_blind_fp16/2026-12-01_08-36-35/`.

## Nhận xét qua các lần chạy
- **2026-12-01_08-36-35 (ok, valid=yes, 682 s):** PSNR trung bình **trùng E16 tới 3 chữ số thập phân ở cả 12 ô** (chênh trung bình theo ảnh: CBSD68 −0.00014, Kodak −0.00018, McMaster −0.00017, Urban100 −0.00007 dB; chênh lớn nhất trên một ảnh 0.0025 dB).
  Chỉ riêng 147 lượt ảnh Urban100 mà E16 chạy fp32: chênh −0.00015 dB (max 0.0012); 153 lượt fp16 ở cả hai lần: giống hệt (chênh 0). → **bảng chính (fp32, Urban100 một phần fp16) và bảng fp16 là một**; fallback fp16 ở Urban100 không làm lệch số.
- Tốc độ/VRAM (forward, trung bình 3 σ): CBSD68 0,181 s, McMaster 0,300 s, Kodak 0,464 s, Urban100 0,966 s mỗi ảnh (nhanh hơn fp32 ~2×: 0,388 / 0,622 / 0,976 s); VRAM đỉnh torch: 0,8 / 1,2 / 1,8 / 5,5 GiB (CBSD68 / McMaster / Kodak / Urban100), tức **cả Urban100 vừa 8 GB ở fp16**.
