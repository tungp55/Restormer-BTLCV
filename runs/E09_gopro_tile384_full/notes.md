# E09_gopro_tile384_full

## Mục đích
Xác nhận trên **toàn bộ 1111 ảnh GoPro test** kết quả của E05: Restormer tile 384 / overlap 64 (fp32, cấu hình tốt nhất trên tập con 112 ảnh) hơn full-frame. Tile 384 được chọn *sau khi xem kết quả trên 112 ảnh*,
nên 999 ảnh còn lại là dữ liệu chưa dùng để chọn tham số (kiểm định "độc lập"). So ghép cặp từng ảnh với E04 (full-frame fp16, 32.918 dB), E03 (tiled 720/64 fp32, 33.228 dB) và E07 (NAFNet + TLC, 33.710 dB).

## Cài đặt
Cùng `scripts/e03_gopro_eval.sh tiled` với `TILE=384 OVERLAP=64 PRECISION=fp32`, không `FILE_LIST` (1111 ảnh), ảnh output ở `Restormer/Motion_Deblurring/results/E09_gopro_tile384_full/<attempt>/GoPro/`.
Ước tính thời gian: E05 tile 384/64 fp32 là 4,75 s/ảnh -> khoảng 88 phút suy luận + ~14 phút đánh giá.

## Nhận xét qua các lần chạy
**Attempt `2026-11-30_11-59-55` (ok, valid=yes, 6052 s = suy luận 5195 s + đánh giá ~14 phút):** Restormer tile 384 / overlap 64, fp32, **1111 ảnh**. Không có attempt thất bại. 4,67 s/ảnh (E05 trên 112 ảnh: 4,75), VRAM torch 1394 MiB (nvidia-smi 2055 MiB), 12 cửa sổ/ảnh.
Số liệu: `results/P2_E09_tile384_full.csv`, `results/P2_E09_per_sequence.csv`, `results/P2_paired_tests.csv`, `results/P2_summary.md`. Phân tích đầy đủ: `docs/10_tile_ablation.md`.

| Cấu hình (1111 ảnh) | PSNR (dB) | SSIM (b) | SSIM (a) |
|---|---|---|---|
| **E09 Restormer tile 384/64 fp32** | **33.641** | 0.9661 | 0.9470 |
| E04 Restormer full-frame fp16 | 32.918 | 0.9611 | 0.9398 |
| E03 Restormer tile 720/64 fp32 | 33.228 | 0.9633 | 0.9430 |
| E07 NAFNet + TLC full-frame fp16 | 33.710 | 0.9668 | 0.9473 |
| (ảnh mờ) | 25.640 | 0.8597 | 0.7903 |

Kiểm định ghép cặp (PSNR từng ảnh, d = A − B):

| A − B | Ảnh | trung bình [CI 95%] | trung vị | A tốt hơn | t-test p |
|---|---|---|---|---|---|
| **E09 − E04** | 1111 | **+0.723** [+0.670, +0.776] | +0.481 | 1054/1111 (94,9%) | 5e-122 |
| E09 − E04 | **999 ảnh không dùng để chọn tile 384** | **+0.728** [+0.672, +0.784] | +0.495 | 947/999 (94,8%) | 1e-110 |
| E09 − E04 | 112 ảnh (tập chọn tham số) | +0.676 [+0.511, +0.842] | +0.425 | 107/112 (95,5%) | 8e-13 |
| E09 − E03 (tile 720/64) | 1111 | +0.413 [+0.377, +0.449] | +0.240 | 1045/1111 (94,1%) | 3e-92 |
| E07 (NAFNet+TLC) − E09 | 1111 | +0.069 [+0.042, +0.097] | +0.024 | 609/1111 (54,8%) | 8e-7 |
| E07 − E09 | 999 | +0.072 [+0.042, +0.102] | +0.026 | 551/999 (55,2%) | 2e-6 |
| E07 − E09 | 112 | +0.043 [−0.013, +0.099] | +0.002 | 58/112 (51,8%) | 0.13 |

- **Kết quả E05 đứng vững và không bị lạc quan do chọn tham số:** trên 999 ảnh chưa dùng để chọn tile 384, gain là +0.728 dB, thậm chí hơi lớn hơn trên 112 ảnh chọn (+0.676); CI hai tập chồng nhau. Dương ở **11/11 sequence** (từ +0.078 ở `GOPR0396_11_00` đến +1.456 ở `GOPR0854_11_00`).
  Restormer tile 384/64 đạt **33.641 dB**, hơn full-frame 0.72 dB và hơn tiled 720/64 (E03) 0.41 dB. Kiểm tra nhất quán: E09 giới hạn trên 112 ảnh trùng E05 tile 384/64 từng ảnh (sai khác lớn nhất 0.000000 dB).
- **So với NAFNet + TLC (33.710):** thấp hơn **0.069 dB** (CI [+0.042, +0.097] cho NAFNet; NAFNet tốt hơn ở 54,8% ảnh). Trên 112 ảnh (P1) khoảng cách này +0.043 dB "không phân biệt được" chỉ vì mẫu nhỏ; trên 1111 ảnh nó **phân biệt được nhưng rất nhỏ** (d_z = 0.15),
  so với khoảng cách +0.792 dB giữa NAFNet và Restormer full-frame (E04): tile 384 xoá 91% khoảng cách đó (0.723 / 0.792). Vẫn là NAFNet-TLC nhỉnh hơn, không phải ngang nhau.
- **Lưu ý:** đây vẫn là kết quả **ở thời điểm test** (đổi cách suy luận, không đổi model, không train lại). Tile 384/64 chậm hơn full-frame fp16 khoảng 3,3× (4,67 vs 1,41 s/ảnh, fp32 vs fp16; ước lượng vì GPU dùng chung), nhưng dùng ít VRAM hơn nhiều (1,4 vs 4,2 GiB).
  Chưa chạy tile 384 ở fp16 (E05: fp16 không đổi PSNR ở tile 720).
- Ảnh output: `Restormer/Motion_Deblurring/results/E09_gopro_tile384_full/2026-11-30_11-59-55/GoPro/` (1111 ảnh).
