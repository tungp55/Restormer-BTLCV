# E10_baselines_tile_subset112

## Mục đích
Hiện tượng "tile nhỏ hơn full-frame" (E05) có riêng ở Restormer không? Chạy tile 384/64 và 720/64 cho **NAFNet (không TLC)** và **MPRNet** trên 112 ảnh của E05, fp16 như full-frame của chúng (E06/E07c),
để chênh lệch so với full-frame chỉ do tiling. NAFNet chạy **không TLC** vì TLC và tiling cùng làm thống kê cục bộ (TLC thay pooling toàn cục bằng pooling cục bộ cửa sổ 384).
Giả thuyết ban đầu: CNN thuần ít bị ảnh hưởng. **Lưu ý:** cả hai baseline *có* gom thống kê toàn cục (MPRNet: `CALayer` với `AdaptiveAvgPool2d(1)`; NAFNet: SCA với `AdaptiveAvgPool2d(1)`), nên thí nghiệm này kiểm tra
độ nhạy với thống kê toàn cục, không phải "attention vs CNN không attention".

## Cài đặt
`scripts/e10_baselines_tile.sh` (mỗi cấu hình một attempt qua `run.sh` -> `scripts/baseline_gopro_eval.sh`, `test_baseline_deblur.py --tile --tile_overlap`, đã có từ P1 nhưng chưa dùng).
Full-frame NAFNet không TLC tái dùng **E07c** (cùng giao thức: fp16, cùng 112 ảnh); full-frame MPRNet chạy lại trên tập con trong E10 (và so với E06 giới hạn trên 112 ảnh để kiểm tra tính xác định).
Ảnh: `baselines/results/E10_baselines_tile_subset112/<attempt>/GoPro/`.

## Nhận xét qua các lần chạy
Cả 5 attempt đều ok, valid=yes, không có lần thất bại. 112 ảnh của E05, fp16 autocast, mọi so sánh ghép cặp từng ảnh với full-frame của chính model (`results/P2_E10_baselines.csv`, `results/P2_paired_tests.csv`, hình `results/P2_E10_baselines.png`).

| Attempt | Model / cấu hình | PSNR (dB) | Δ vs full-frame [CI 95%] | Ảnh tốt hơn | s/ảnh | VRAM torch (MiB) | Thời gian attempt |
|---|---|---|---|---|---|---|---|
| (E07c) | NAFNet không TLC, full-frame | 32.999 | | | 0,54 | 2085 | |
| `2026-11-30_11-36-01` | NAFNet không TLC, tile 384/64 | 33.517 | **+0.519** [+0.372, +0.665] | 98/112 | 0,75 | 667 | 181 s |
| `2026-11-30_11-39-05` | NAFNet không TLC, tile 720/64 | 33.254 | **+0.256** [+0.186, +0.326] | 101/112 | 0,53 | 1343 | 151 s |
| `2026-11-30_11-41-40` | MPRNet, full-frame | 32.512 | | | 1,87 | 4365 | 301 s |
| `2026-11-30_11-46-44` | MPRNet, tile 384/64 | 33.053 | **+0.541** [+0.402, +0.680] | 101/112 | 3,27 | 811 | 458 s |
| `2026-11-30_11-54-26` | MPRNet, tile 720/64 | 32.812 | **+0.300** [+0.228, +0.373] | 102/112 | 2,08 | 2515 | 325 s |
| (E05, fp32) | Restormer tile 384/64 vs full-frame fp16 | 33.504 | +0.676 [+0.511, +0.842] | 107/112 | 4,75 | 1394 | |
| (E05, fp32) | Restormer tile 720/64 vs full-frame fp16 | 33.115 | +0.287 [+0.179, +0.395] | 103/112 | 3,00 | 4592 | |

- **Giả thuyết "CNN thuần gần như không được lợi từ tiling" bị bác bỏ.** Cả NAFNet và MPRNet tăng +0.52 / +0.54 dB ở tile 384 và +0.26 / +0.30 dB ở tile 720, mọi p ≤ 1e-10, tốt hơn trên 98-102/112 ảnh: **cùng cỡ với Restormer (+0.68 / +0.29)**.
  Phần Restormer nhiều hơn là nhỏ: ở tile 384 hơn NAFNet +0.158 dB (CI [+0.099, +0.216], 91/112 ảnh) và hơn MPRNet +0.136 dB (CI [+0.007, +0.264], p = 0.038, sát ngưỡng); ở tile 720 **không phân biệt được** (hơn NAFNet +0.031, CI [−0.048, +0.111]; hơn MPRNet −0.013, CI [−0.100, +0.073]).
  (Wilcoxon của hiệu Restormer − NAFNet ở 720 là p = 1.8e-7 trong khi t-test p = 0.44: phân phối hiệu lệch đuôi; hiệu có xu hướng dương ở đa số ảnh nhưng vài ảnh ngoại lệ kéo trung bình về 0. Kết luận theo trung bình giữ nguyên.)
- **Vì sao "CNN thuần" không phải cách đúng để diễn đạt:** cả hai baseline đều có **pooling toàn cục trong channel attention** (MPRNet: `CALayer` với `AdaptiveAvgPool2d(1)`; NAFNet: Simplified Channel Attention với `AdaptiveAvgPool2d(1)`), nên thống kê toàn cục của chúng cũng lệch giữa patch train 256 và ảnh test 1280×720.
  Thí nghiệm này chỉ cho thấy hiện tượng **không riêng MDTA của Restormer** mà chung cho model có thống kê toàn cục; nó **không** kiểm tra được model hoàn toàn không có phép toàn cục (không có model như vậy trong bộ baseline).
- **TLC ≈ tile 384.** NAFNet không TLC ở tile 384/64 (33.517) so với NAFNet + TLC full-frame (E07 trên 112 ảnh, 33.547): −0.030 dB (CI [−0.060, −0.0005], p = 0.046; 49/112 ảnh): gần như bằng nhau, và TLC bản thân cho +0.549 dB (E07 − E07c, CI [+0.402, +0.695]).
  Phù hợp với việc TLC thay pooling toàn cục bằng pooling cửa sổ 384 px: tile 384 cho NAFNet hầu như tái tạo TLC. Vì vậy **TLC + tile là cùng một cơ chế**, và NAFNet + TLC ≈ Restormer tile 384 (+0.043 dB ở P1) khớp với việc cả hai chỉ "sửa" cùng một lệch phân phối train/test.
- **Kiểm tra nhất quán:** MPRNet full-frame chạy lại trên tập con (attempt `11-41-40`) trùng E06 từng ảnh (sai khác lớn nhất 0.000000 dB), nên suy luận xác định và giao thức E10 giống E06.
- **Lưu ý khi so với Restormer:** các dòng Restormer là E05 (tile fp32, full-frame fp16); E05 đã chứng minh fp16 = fp32 ở tile 720 (−0.0000 dB), baseline thì chạy fp16 cả tile lẫn full-frame (NAFNet fp16 = fp32: −0.0003 dB, E07d).
- Thời gian: tile chậm hơn full-frame 1,4× (NAFNet 384: 0,75 vs 0,54 s/ảnh) đến 1,75× (MPRNet 384: 3,27 vs 1,87); VRAM giảm mạnh (MPRNet 4365 → 811 MiB). Ảnh output: `baselines/results/E10_baselines_tile_subset112/<attempt>/GoPro/`.
