# E11c_p3_eval_tile384

## Mục đích
**Phép đánh giá bổ sung** (không có trong kế hoạch P3, không train lại): cùng 5 checkpoint cuối (iter 20 000) của E11-E14 đánh giá bằng **tiled inference 384 / overlap 64, fp32** trên cùng 112 ảnh (tập con E05), thay cho full-frame fp16 của phép đánh giá chính.
Lý do: P2 cho thấy cách suy luận (full-frame hay tile) làm PSNR của Restormer đổi ~0.7 dB, và model nhỏ ở đây được train trên patch 128 nhưng đánh giá full-frame 1280×720; cần biết các delta của P3 có còn đúng dưới một cách suy luận khác không.
Tile 384/64 fp32 là cấu hình tốt nhất của E05/E09, **chọn từ trước** (không chọn theo kết quả P3). Số chính của P3 vẫn là full-frame fp16 (`runs/E11_*` ... `runs/E14_*`).

## Cài đặt
`scripts/p3_tile_eval.sh` (mỗi checkpoint một attempt qua `run.sh -C Restormer/Motion_Deblurring`, `scripts/e03_gopro_eval.sh tiled` với `WEIGHTS`, `NET_CONFIG`, `FILE_LIST`, `TILE=384 OVERLAP=64 PRECISION=fp32`). Ảnh: `Restormer/Motion_Deblurring/results/E11c_p3_eval_tile384/<attempt>/GoPro/`.
`metrics.json` có `weights` (đường dẫn checkpoint) để biết attempt nào ứng với model nào. Tổng hợp: `scripts/summarize_p3.py` → `results/P3_tile384_supplement.{csv,md}`.

## Nhận xét qua các lần chạy
Cả 5 attempt ok, valid=yes (200-234 s mỗi attempt; 12 cửa sổ/ảnh, VRAM torch 0.4-0.7 GiB).

| Attempt | Model | PSNR tile 384/64 | SSIM (b) | PSNR full-frame (chính) | tile − full | Δ vs E11 trung bình, tile | Δ vs E11 trung bình, full-frame |
|---|---|---|---|---|---|---|---|
| `2026-12-01_06-18-32` | E11 seed 100 | 27.970 | 0.9033 | 27.322 | +0.648 | −0.103 | −0.076 |
| `2026-12-01_06-22-30` | E11 seed 200 | 28.177 | 0.9061 | 27.474 | +0.703 | +0.103 | +0.076 |
| `2026-12-01_06-26-28` | E12 L1 + FFT | 28.107 | 0.9045 | 27.401 | +0.706 | +0.033 | +0.002 |
| `2026-12-01_06-30-26` | E13 FFN thường | 27.591 | 0.8960 | 27.068 | +0.522 | −0.483 | −0.330 |
| `2026-12-01_06-33-50` | E14 MDTA không dwconv | 27.944 | 0.9023 | 27.307 | +0.637 | −0.129 | −0.091 |

- **Tile 384/64 cho +0.52 đến +0.71 dB cho cả 5 model**, cùng cỡ gain +0.68 dB của Restormer đầy đủ ở E05 (112 ảnh): hiện tượng của P2 cũng xuất hiện ở model nhỏ train từ đầu trên patch 128.
- **Kết luận của P3 không đổi theo cách suy luận:** seed spread của E11 = 0.207 dB (full-frame 0.152); E12 +0.033 (0.16 × spread, trong noise); E14 −0.129 (0.6 × spread, trong noise); E13 −0.483 (2.3 × spread; ghép cặp theo ảnh so với seed 100 −0.379, CI [−0.429, −0.330]) vẫn dưới cả hai seed. Thứ tự các run giống hệt full-frame.
- Gain của tile nhỏ hơn ở E13 (+0.52 so với +0.64-0.71 của các run còn lại); chưa kiểm tra nguyên nhân.
