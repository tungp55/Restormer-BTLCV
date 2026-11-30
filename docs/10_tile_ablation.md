# 10. Củng cố kết quả tile: không chồng lấn, 1111 ảnh, baseline (P2: E08, E08b, E09, E10)

Tiếp theo [08](08_eval_fullframe_and_tile_sweep.md) (E05: tile 384/64 hơn full-frame +0.68 dB trên 112 ảnh) và [09](09_baselines_gopro.md) (NAFNet + TLC ≈ Restormer tile 384). Ba câu hỏi của P2:

1. **E08:** tiling giúp nhờ **cửa sổ attention nhỏ hơn** hay nhờ **lấy trung bình ở vùng chồng lấn**?
2. **E09:** kết quả tile 384/64 có đứng vững trên **toàn bộ 1111 ảnh** (kể cả 999 ảnh không dùng để chọn tile 384) không?
3. **E10:** hiện tượng có **riêng ở Restormer** (attention toàn cục) không, hay baseline (NAFNet, MPRNet) cũng bị?

Quy ước log/attempt: [00](00_logging.md). Ghi chú chi tiết: `runs/E08_*/notes.md`, `runs/E08b_*/notes.md`, `runs/E09_*/notes.md`, `runs/E10_*/notes.md`.

| Experiment | Việc làm | Dữ liệu |
|---|---|---|
| `E08_gopro_tile_nooverlap` | Restormer, **overlap 0** (stride = tile), tile 256 / 384 / 512 / 720, fp32, mã tiling y như E03-E05 (cửa sổ cuối dịch lùi) | 112 ảnh (tập con E05) |
| `E08b_gopro_tile_disjoint` | (bổ sung) như E08 nhưng cửa sổ cuối **bị cắt** (`--last_window partial`) nên các cửa sổ **rời nhau hoàn toàn**, không pixel nào được trung bình | 112 ảnh |
| `E09_gopro_tile384_full` | Restormer tile 384 / overlap 64, fp32, đủ 1111 ảnh | 1111 ảnh |
| `E10_baselines_tile_subset112` | NAFNet (không TLC) và MPRNet, tile 384/64 và 720/64 (+ MPRNet full-frame), fp16, so với full-frame của chính model | 112 ảnh |

## 10.1. Script (mở rộng script có sẵn, không sửa `Restormer/` hay `baselines/`)

| Script | Thay đổi / việc làm |
|---|---|
| `scripts/test_motion_deblur_tiled.py` | Thêm `--last_window shift\|partial`. `shift` (mặc định) = hành vi E03-E05: cửa sổ cuối dịch lùi để chạm biên. `partial` = giữ lưới stride, cắt cửa sổ cuối tại biên (nhỏ hơn tile); với `--tile_overlap 0` các cửa sổ rời nhau. Cũng ghi `mean_coverage` (số cửa sổ phủ trung bình mỗi pixel) và `frac_px_multi_covered` (tỷ lệ pixel được ≥ 2 cửa sổ phủ) vào `timing.json`. Mặc định **trùng từng bit** với E05 (kiểm tra trên 3 ảnh: tile 384/64, sai khác lớn nhất 0 mức xám) |
| `scripts/e03_gopro_eval.sh` | Thêm biến môi trường `LAST_WINDOW` (shift/partial), ghi `last_window` vào `metrics.json` |
| `scripts/e05_tile_sweep.sh` | Thêm biến `EXP` (mặc định E05) và trường thứ 5 tuỳ chọn `<mode>:<tile>:<overlap>:<precision>[:<last_window>]`; dùng chung tập con 112 ảnh của E05 |
| `scripts/e10_baselines_tile.sh` | Mới (nhỏ): chạy các cấu hình `<model>:<tile>:<overlap>` của E10, mỗi cấu hình một attempt qua `run.sh` → `baseline_gopro_eval.sh` (đã có `--tile`, chưa từng dùng ở P1) |
| `scripts/summarize_p2.py` | Mới: đọc các attempt hợp lệ → `results/P2_*.csv`, `results/P2_summary.md`, hai hình, kiểm định ghép cặp (dùng `paired_psnr.py`), kiểm tra nhất quán |

## 10.2. Lệnh chạy

```bash
cd ~/DiHoc/CV/BTL
free -h                                   # máy 14 GB RAM, GPU 8 GB: kiểm tra trước, chạy GPU tuần tự từng job một
R="conda run --no-capture-output -n restormer"

# E08 / E08b: 4 attempt mỗi experiment (~25-30 phút mỗi experiment)
EXP=E08_gopro_tile_nooverlap $R scripts/e05_tile_sweep.sh tiled:256:0:fp32 tiled:384:0:fp32 tiled:512:0:fp32 tiled:720:0:fp32
EXP=E08b_gopro_tile_disjoint $R scripts/e05_tile_sweep.sh tiled:256:0:fp32:partial tiled:384:0:fp32:partial tiled:512:0:fp32:partial tiled:720:0:fp32:partial

# E10: 5 attempt (NAFNet 384/720, MPRNet full/384/720); NAFNet full-frame không TLC dùng lại E07c
$R scripts/e10_baselines_tile.sh

# E09: 1111 ảnh, tile 384/64 fp32 (~1 giờ 50 phút gồm đánh giá)
$R scripts/run.sh -C Restormer/Motion_Deblurring -n "..." E09_gopro_tile384_full -- \
    env TILE=384 OVERLAP=64 PRECISION=fp32 bash ../../scripts/e03_gopro_eval.sh tiled

$R python scripts/summarize_p2.py         # bảng, hình, kiểm định ghép cặp, kiểm tra nhất quán
```

Ảnh output: `Restormer/Motion_Deblurring/results/<EXP_ID>/<attempt>/GoPro/` (Restormer), `baselines/results/<EXP_ID>/<attempt>/GoPro/` (baseline); không vào git. Metric tính từ PNG như mọi experiment trước.

## 10.3. Các attempt

| Experiment | Attempt | Cấu hình | valid | Thời gian |
|---|---|---|---|---|
| E08 | `2026-11-30_10-40-28` | tile 256, overlap 0, shift, fp32 | yes | 368 s |
| E08 | `2026-11-30_10-46-39` | tile 384, overlap 0, shift, fp32 | yes | 442 s |
| E08 | `2026-11-30_10-54-04` | tile 512, overlap 0, shift, fp32 | yes | 569 s |
| E08 | `2026-11-30_11-03-36` | tile 720, overlap 0, shift, fp32 | yes | 424 s |
| E08b | `2026-11-30_11-10-45` | tile 256, overlap 0, partial, fp32 | yes | 349 s |
| E08b | `2026-11-30_11-16-38` | tile 384, overlap 0, partial, fp32 | yes | 365 s |
| E08b | `2026-11-30_11-22-47` | tile 512, overlap 0, partial, fp32 | yes | 370 s |
| E08b | `2026-11-30_11-29-00` | tile 720, overlap 0, partial, fp32 | yes | 386 s |
| E10 | `2026-11-30_11-36-01` | NAFNet không TLC, tile 384/64, fp16 | yes | 181 s |
| E10 | `2026-11-30_11-39-05` | NAFNet không TLC, tile 720/64, fp16 | yes | 151 s |
| E10 | `2026-11-30_11-41-40` | MPRNet full-frame, fp16 | yes | 301 s |
| E10 | `2026-11-30_11-46-44` | MPRNet tile 384/64, fp16 | yes | 458 s |
| E10 | `2026-11-30_11-54-26` | MPRNet tile 720/64, fp16 | yes | 325 s |
| E09 | `2026-11-30_11-59-55` | tile 384, overlap 64, fp32, 1111 ảnh | yes | 6052 s (suy luận 5195 + đánh giá ~14 phút) |

Không có attempt thất bại. Trước khi chạy, `--last_window` và đường tiling của `test_baseline_deblur.py` (chưa từng dùng ở P1) được thử trên 3 ảnh (không log, output ở thư mục tạm): chế độ mặc định của Restormer trùng từng bit với PNG của E05;
NAFNet/MPRNet tile 384 và 720 chạy được, 12 / 2 forward mỗi ảnh, PSNR hợp lý.

## 10.4. E08 / E08b: cửa sổ nhỏ hay trung bình vùng chồng?

Cùng 112 ảnh, cùng checkpoint, fp32, full-frame fp16 làm mốc (32.828 dB, `results/P2_summary.md`, `results/P2_E08_overlap.csv`).

### Bố cục cửa sổ thực tế (ảnh 1280×720)

Cửa sổ cuối của mỗi trục (kiểu `shift`) dịch lùi để chạm biên, nên "overlap 0" không có nghĩa là không chồng lấn trừ khi tile chia hết kích thước ảnh. Vì vậy E08b (cửa sổ cuối bị cắt) là phép đối chứng đúng cho câu hỏi này.

| Tile | Cấu hình | y bắt đầu | x bắt đầu | Cửa sổ | Pixel được ≥ 2 cửa sổ phủ | Độ phủ TB |
|---|---|---|---|---|---|---|
| 256 | E05 (overlap 32) | 0, 224, 448, 464 | 0, 224, 448, 672, 896, 1024 | 24 | 52,0% | 1,71× |
| 256 | E08 (ov 0, shift) | 0, 256, 464 | 0, 256, 512, 768, 1024 | 15 | 6,7% | 1,07× |
| 256 | E08b (ov 0, partial) | 0, 256, 512 | 0, 256, 512, 768, 1024 | 15 | **0%** | 1,00× |
| 384 | E05 (overlap 64) | 0, 320, 336 | 0, 320, 640, 896 | 12 | 62,7% | 1,92× |
| 384 | E08 | 0, 336 | 0, 384, 768, 896 | 8 | 25,3% | 1,28× |
| 384 | E08b | 0, 384 | 0, 384, 768, 1152 | 8 | **0%** | 1,00× |
| 512 | E05 (overlap 64) | 0, 208 | 0, 448, 768 | 6 | 53,8% | 1,71× |
| 512 | E08 | 0, 208 | 0, 512, 768 | 6 | 53,8% | 1,71× |
| 512 | E08b | 0, 512 | 0, 512, 1024 | 6 | **0%** | 1,00× |
| 720 | E05 (overlap 64) | 0 | 0, 560 | 2 | 12,5% | 1,12× |
| 720 | E08 | 0 | 0, 560 | 2 | 12,5% | 1,12× |
| 720 | E08b | 0 | 0, 720 | 2 | **0%** | 1,00× |

E08 720/0 = E05 720/64 (cùng cửa sổ): PSNR từng ảnh trùng, sai khác lớn nhất 0.000000 dB (kiểm tra tính xác định). E05 dùng overlap **32** cho tile 256 (không phải 64).

### Kết quả (PSNR trung bình, 112 ảnh; Δ ghép cặp so với full-frame fp16 kèm CI 95%)

| Tile | Cấu hình | PSNR (dB) | SSIM (b) | Δ vs full-frame [CI 95%] | s/ảnh |
|---|---|---|---|---|---|
| 256 | E05 overlap 32 | 33.493 | 0.9641 | +0.665 [+0.462, +0.869] | 3,98 |
| 256 | E08 overlap 0 (shift) | 33.273 | 0.9628 | +0.445 [+0.251, +0.639] | 2,48 |
| 256 | E08b rời nhau | 33.163 | 0.9620 | +0.336 [+0.147, +0.524] | 2,32 |
| 384 | E05 overlap 64 | **33.504** | 0.9642 | +0.676 [+0.511, +0.842] | 4,75 |
| 384 | E08 | 33.416 | 0.9638 | +0.589 [+0.426, +0.751] | 3,14 |
| 384 | E08b | 33.293 | 0.9630 | +0.465 [+0.299, +0.632] | 2,45 |
| 512 | E05 overlap 64 | 33.416 | 0.9640 | +0.588 [+0.449, +0.728] | 4,33 |
| 512 | E08 | 33.360 | 0.9637 | +0.533 [+0.398, +0.667] | 4,28 |
| 512 | E08b | 33.226 | 0.9625 | +0.398 [+0.229, +0.566] | 2,50 |
| 720 | E05 overlap 64 (= E08) | 33.115 | 0.9618 | +0.287 [+0.179, +0.395] | 3,00 |
| 720 | E08b | 33.042 | 0.9612 | +0.214 [+0.101, +0.328] | 2,64 |

![E08: gain của tiling có và không có overlap; bên phải: gain theo khoảng cách tới đường nối (tile 384)](../results/P2_E08_overlap.png)

### Phân rã gain của tiling (ghép cặp từng ảnh, d tính bằng dB, CI 95%; `results/P2_paired_tests.csv`)

Gain tổng (E05 − full-frame) = **hiệu ứng cửa sổ nhỏ** (E08b − full-frame, không có trung bình nào) + **hiệu ứng vùng chồng/trung bình** (E05 − E08b).

| Tile | Tổng (E05 − full) | Cửa sổ nhỏ (rời nhau − full) | Vùng chồng (E05 − rời nhau) | Phần gain do cửa sổ nhỏ | Ảnh có E05 > rời nhau |
|---|---|---|---|---|---|
| 256 | +0.665 [+0.462, +0.869] | +0.336 [+0.147, +0.524] | +0.330 [+0.285, +0.374] | 50% | 106/112 |
| 384 | +0.676 [+0.511, +0.842] | +0.465 [+0.299, +0.632] | +0.211 [+0.159, +0.263] | 69% | 103/112 |
| 512 | +0.588 [+0.449, +0.728] | +0.398 [+0.229, +0.566] | +0.191 [+0.112, +0.269] | 68% | 100/112 |
| 720 | +0.287 [+0.179, +0.395] | +0.214 [+0.101, +0.328] | +0.073 [+0.052, +0.093] | 75% | 92/112 |

(Tỷ lệ "phần gain do cửa sổ nhỏ" là tỷ số hai trung bình, không có CI riêng; CI của hai thành phần ở trong bảng. p-value của thành phần "cửa sổ nhỏ": 6e-4 (256), 2e-7 (384), 8e-6 (512), 3e-4 (720); của "vùng chồng": ≤ 5e-6 ở cả bốn; hai phía, chưa hiệu chỉnh nhiều phép so.)

### Chẩn đoán: gain theo khoảng cách tới đường nối (`results/P2_E08b_seam_profile.csv`)

Thành phần "vùng chồng" gồm hai thứ không tách được bằng số liệu trên: (a) trung bình hai dự đoán (một dạng ensemble) và (b) **pixel sát biên cửa sổ rời nhau chỉ thấy ngữ cảnh reflect-padding**, nên bị suy giảm; vùng chồng thay các pixel đó bằng dự đoán ở phần trong của cửa sổ kề.
Để tách, PSNR gộp (pooled MSE trên 112 ảnh) được tính theo khoảng cách tới đường nối gần nhất của lưới rời nhau (cùng các pixel cho cả ba cấu hình), tile 384:

| Cách đường nối | Tỷ lệ pixel | Rời nhau − full-frame | E05 (overlap) − full-frame | E05 − rời nhau |
|---|---|---|---|---|
| 0-8 px | 5,9% | **−1.363** | +0.660 | +2.022 |
| 8-16 px | 5,7% | −0.269 | +0.609 | +0.878 |
| 16-32 px | 10,9% | +0.137 | +0.605 | +0.467 |
| 32-64 px | 19,9% | +0.408 | +0.561 | +0.152 |
| ≥ 64 px | 57,6% | **+0.660** | +0.558 | −0.102 |

Cùng mẫu ở tile 256 (≥ 64 px: rời +0.827, overlap +0.785; 0-8 px: −1.594 vs +0.357), 512 (≥ 64 px: +0.526 vs +0.525; 0-8 px: −1.620 vs +0.593) và 720 (≥ 64 px, 90% diện tích: +0.195 vs +0.194; 0-8 px: −2.406 vs −0.116;
xem file CSV). Ở phần trong (≥ 64 px), **overlap + trung bình không giúp thêm** so với tile rời nhau; gain của "vùng chồng" nằm gần như hoàn toàn ở những pixel sát đường nối.
Đồng thời gain ở phần trong **tăng đều khi tile nhỏ lại** (720: +0.195, 512: +0.526, 384: +0.660, 256: +0.827 dB), nên cửa sổ nhỏ hơn luôn tốt hơn ở phần trong; việc tổng gain bão hòa ở 256-384 (E05) là do số đường nối tăng
(thiệt hại ở biên) chứ không phải do cửa sổ nhỏ hơn hết có ích.

## 10.5. E09: tile 384/64 trên đủ 1111 ảnh

Cùng cấu hình tốt nhất của E05 (fp32, tile 384, overlap 64), chạy trên toàn bộ GoPro test: 4,67 s/ảnh, VRAM torch 1394 MiB (nvidia-smi 2055 MiB), 12 cửa sổ/ảnh. Tile 384 được chọn sau khi xem kết quả trên 112 ảnh,
nên **999 ảnh còn lại là dữ liệu chưa tham gia vào việc chọn tham số** (`results/P2_E09_tile384_full.csv`, `results/P2_E09_per_sequence.csv`).

| Cấu hình | PSNR 1111 ảnh | SSIM (b) | PSNR 999 ảnh (không dùng để chọn) | PSNR 112 ảnh (tập chọn) |
|---|---|---|---|---|
| **E09 Restormer tile 384/64 fp32** | **33.641** | 0.9661 | 33.656 | 33.504 |
| E04 Restormer full-frame fp16 | 32.918 | 0.9611 | 32.928 | 32.828 |
| E03 Restormer tile 720/64 fp32 | 33.228 | 0.9633 | 33.240 | 33.115 |
| E07 NAFNet + TLC full-frame fp16 | 33.710 | 0.9668 | 33.728 | 33.547 |

(Mốc paper cho Restormer: 32.92 / 0.961 là full-frame; số 33.641 là kết quả của cách suy luận khác, không phải model tốt hơn.)

| Ghép cặp d = A − B | Ảnh | trung bình [CI 95%] | trung vị | A tốt hơn | t-test p | Wilcoxon p | d_z |
|---|---|---|---|---|---|---|---|
| **E09 − E04 (full-frame fp16)** | 1111 | **+0.723** [+0.670, +0.776] | +0.481 | 1054/1111 (94,9%) | 5e-122 | 4e-162 | 0.80 |
| E09 − E04 | **999 (độc lập với việc chọn)** | **+0.728** [+0.672, +0.784] | +0.495 | 947/999 (94,8%) | 1e-110 | 2e-146 | 0.81 |
| E09 − E04 | 112 (tập chọn) | +0.676 [+0.511, +0.842] | +0.425 | 107/112 (95,5%) | 8e-13 | 2e-17 | 0.76 |
| E09 − E03 (tile 720/64 fp32) | 1111 | +0.413 [+0.377, +0.449] | +0.240 | 1045/1111 (94,1%) | 3e-92 | 1e-155 | 0.67 |
| E07 (NAFNet + TLC) − E09 | 1111 | +0.069 [+0.042, +0.097] | +0.024 | 609/1111 (54,8%) | 8e-7 | 2e-7 | 0.15 |
| E07 − E09 | 999 | +0.072 [+0.042, +0.102] | +0.026 | 551/999 (55,2%) | 2e-6 | 3e-7 | 0.15 |
| E07 − E09 | 112 | +0.043 [−0.013, +0.099] | +0.002 | 58/112 (51,8%) | 0.13 | 0.26 | 0.14 |

Kiểm tra nhất quán: E09 giới hạn trên 112 ảnh trùng E05 tile 384/64 từng ảnh (sai khác lớn nhất 0.000000 dB).

**Nhận xét:**

- **Kết quả E05 đứng vững trên toàn bộ test set và không bị lạc quan do chọn tham số:** gain trên 999 ảnh độc lập là +0.728 dB (CI [+0.672, +0.784]), không thấp hơn trên 112 ảnh dùng để chọn (+0.676; CI chồng nhau). Dương ở **11/11 sequence**
  (trung bình từ +0.078 ở `GOPR0396_11_00` đến +1.456 ở `GOPR0854_11_00`).
- **Gain theo ảnh không đồng đều:** tile 384 kém hơn full-frame ở **57/1111 ảnh (5,1%)**, tệ nhất −6.24 dB (`GOPR0384_11_00-000086`; kế tiếp −5.25 `GOPR0384_11_00-000048`, −4.48 `GOPR0384_11_05-004081`), trong khi tốt nhất +6.23 dB (`GOPR0854_11_00-000080`). Trung vị +0.48 dB, phân vị 95 là +2.40 dB.
  Các ảnh thua tập trung ở sequence `GOPR0384`; nguyên nhân chưa kiểm tra (giả thuyết: cảnh cần ngữ cảnh toàn cục hơn là thống kê cục bộ). Vì vậy "tile 384 hơn full-frame" đúng **về trung bình và với 95% ảnh**, không phải với mọi ảnh.
- **So với NAFNet + TLC (33.710):** thấp hơn 0.069 dB, **phân biệt được nhưng rất nhỏ** (CI [+0.042, +0.097], d_z = 0.15, NAFNet tốt hơn ở 54,8% ảnh). Ở P1, trên 112 ảnh, khoảng cách này (+0.043) "không phân biệt được" vì mẫu nhỏ; với 1111 ảnh thì có độ phân giải đủ để thấy.
  So với khoảng cách NAFNet − Restormer full-frame là +0.792 dB, tile 384 xoá **91%** khoảng cách đó (0.723 / 0.792).
- **Chi phí:** 4,67 s/ảnh (fp32) so với 1,41 s/ảnh của full-frame fp16 (~3,3×; ước lượng vì GPU dùng chung), VRAM torch 1,4 vs 4,2 GiB. Chưa chạy tile 384 ở fp16 (E05: fp16 không đổi PSNR ở tile 720).
- Đây là cải thiện **lúc test** (đổi cách suy luận, không đổi trọng số), nên không phải "Restormer tốt hơn paper": số để so với paper vẫn là E04 (32.918 dB).

## 10.6. E10: tiling cho baseline (112 ảnh)

NAFNet **không TLC** (TLC và tiling cùng làm thống kê cục bộ; full-frame không TLC dùng lại E07c) và MPRNet; tile 384/64 và 720/64; fp16 cho cả tile lẫn full-frame của chính model (nên chênh lệch chỉ do tiling).
Dòng Restormer là E05 (tile fp32, full-frame fp16; E05 đã chỉ ra fp16 = fp32 ở tile 720). Δ là ghép cặp từng ảnh so với full-frame **của cùng model** (`results/P2_E10_baselines.csv`).

| Model | Cấu hình | PSNR (dB) | SSIM (b) | Δ vs full-frame [CI 95%] | Ảnh tốt hơn | t-test p | s/ảnh | VRAM torch (MiB) |
|---|---|---|---|---|---|---|---|---|
| Restormer | full-frame fp16 | 32.828 | 0.9602 | | | | 1,40 | 4315 |
| Restormer | tile 384/64 | 33.504 | 0.9642 | **+0.676** [+0.511, +0.842] | 107/112 | 8e-13 | 4,75 | 1394 |
| Restormer | tile 720/64 | 33.115 | 0.9618 | **+0.287** [+0.179, +0.395] | 103/112 | 7e-7 | 3,00 | 4592 |
| NAFNet (không TLC) | full-frame | 32.999 | 0.9617 | | | | 0,54 | 2085 |
| NAFNet (không TLC) | tile 384/64 | 33.517 | 0.9646 | **+0.519** [+0.372, +0.665] | 98/112 | 2e-10 | 0,75 | 667 |
| NAFNet (không TLC) | tile 720/64 | 33.254 | 0.9632 | **+0.256** [+0.186, +0.326] | 101/112 | 7e-11 | 0,53 | 1343 |
| MPRNet | full-frame | 32.512 | 0.9567 | | | | 1,87 | 4365 |
| MPRNet | tile 384/64 | 33.053 | 0.9606 | **+0.541** [+0.402, +0.680] | 101/112 | 6e-12 | 3,27 | 811 |
| MPRNet | tile 720/64 | 32.812 | 0.9586 | **+0.300** [+0.228, +0.373] | 102/112 | 5e-13 | 2,08 | 2515 |

![E10: gain của tiling so với full-frame của từng model](../results/P2_E10_baselines.png)

| Gain của Restormer − gain của baseline (ghép cặp theo ảnh) | trung bình [CI 95%] | Restormer lớn hơn ở | t-test p |
|---|---|---|---|
| tile 384/64: Restormer − NAFNet (không TLC) | +0.158 [+0.099, +0.216] | 91/112 | 5e-7 |
| tile 384/64: Restormer − MPRNet | +0.136 [+0.007, +0.264] | 79/112 | 0.038 |
| tile 720/64: Restormer − NAFNet (không TLC) | +0.031 [−0.048, +0.111] | 83/112 | 0.44 |
| tile 720/64: Restormer − MPRNet | −0.013 [−0.100, +0.073] | 59/112 | 0.76 |

Thêm: NAFNet **không TLC** ở tile 384/64 trừ NAFNet **có TLC** full-frame (E07 trên 112 ảnh) = −0.030 dB (CI [−0.060, −0.0005], p = 0.046, 49/112 ảnh): hầu như bằng nhau; TLC tự nó cho +0.549 dB (CI [+0.402, +0.695]).
Kiểm tra nhất quán: MPRNet full-frame chạy lại trên tập con trùng E06 từng ảnh (sai khác lớn nhất 0.000000 dB).

**Nhận xét:**

- **Giả thuyết ban đầu ("CNN thuần gần như không được lợi từ tiling") bị bác bỏ.** Cả hai baseline có gain cùng cỡ Restormer: +0.52 / +0.54 dB ở tile 384 và +0.26 / +0.30 dB ở tile 720 (so với Restormer +0.68 / +0.29), mọi CI không chứa 0, tốt hơn ở 88-91% ảnh.
- **Restormer chỉ nhỉnh hơn một chút:** +0.16 dB (so với NAFNet, CI [+0.10, +0.22]) và +0.14 dB (so với MPRNet, CI [+0.01, +0.26], sát ngưỡng) ở tile 384; ở tile 720 không phân biệt được. Phần gain *riêng* của Restormer vì thế nhỏ (khoảng 20-25% gain của nó ở tile 384) và chỉ chắc chắn với NAFNet.
- **"CNN thuần" không phải cách mô tả đúng cho thí nghiệm này:** cả MPRNet (`CALayer`) lẫn NAFNet (Simplified Channel Attention) đều có `AdaptiveAvgPool2d(1)`, tức thống kê toàn cục trên toàn bộ vùng đầu vào, nên cũng lệch giữa patch train (256) và ảnh test 1280×720.
  Kết quả đúng hơn: hiện tượng gắn với **thống kê toàn cục theo kênh**, không riêng MDTA. Chưa kiểm tra được model không có phép toàn cục nào (không có trong bộ baseline), nên không kết luận được "model thuần cục bộ không bị".
- **TLC ≈ tile 384:** vì TLC thay pooling toàn cục bằng pooling cửa sổ 384 px, NAFNet không TLC + tile 384 gần như tái tạo NAFNet + TLC full-frame (−0.03 dB). Cùng một cơ chế được sửa bằng hai cách; NAFNet + TLC ≈ Restormer tile 384 (P1) cũng nên đọc theo hướng này.
- **Chi phí:** tile chậm hơn full-frame 1,0× (NAFNet 720) đến 1,75× (MPRNet 384); VRAM giảm mạnh (MPRNet: 4365 → 811 MiB). Thời gian là ước lượng (GPU laptop dùng chung).

## 10.7. Trả lời ba câu hỏi của P2, độ tin cậy và giới hạn

| Câu hỏi | Trả lời | Bằng chứng (ghép cặp từng ảnh, CI 95%) |
|---|---|---|
| **E08: cửa sổ nhỏ hay trung bình vùng chồng?** | **Chủ yếu là cửa sổ nhỏ** (50-75% gain), và phần "trung bình" thực chất là **vá đường nối**, không phải ensemble | Tile rời nhau (không pixel nào được trung bình) vẫn hơn full-frame: +0.34 / +0.47 / +0.40 / +0.21 dB ở tile 256 / 384 / 512 / 720, CI đều không chứa 0 (p ≤ 6e-4). Thêm vùng chồng cho thêm +0.33 / +0.21 / +0.19 / +0.07 dB (p ≤ 5e-6). Ở phần trong của tile (≥ 64 px cách đường nối) rời nhau = overlap (+0.66 vs +0.56 dB ở tile 384, +0.20 vs +0.19 ở 720), còn sát đường nối tile rời mất 1.4-2.4 dB mà overlap khôi phục |
| **E09: có đứng vững trên 1111 ảnh?** | **Có**, không bị lạc quan do chọn tham số | Tile 384/64: 33.641 dB, +0.723 dB so với full-frame (CI [+0.670, +0.776], 94,9% ảnh, 11/11 sequence); trên 999 ảnh không dùng để chọn: +0.728 dB (CI [+0.672, +0.784]). Vẫn kém NAFNet + TLC 0.069 dB (CI [+0.042, +0.097]) |
| **E10: có riêng ở Restormer?** | **Không.** NAFNet (không TLC) và MPRNet cũng được lợi cùng cỡ; Restormer chỉ hơn một ít ở tile 384 | Tile 384/64: NAFNet +0.519 [+0.372, +0.665], MPRNet +0.541 [+0.402, +0.680] (Restormer +0.676); tile 720/64: +0.256 / +0.300 (Restormer +0.287). Gain của Restormer lớn hơn NAFNet +0.158 [+0.099, +0.216] và MPRNet +0.136 [+0.007, +0.264] ở tile 384; ở 720 không phân biệt được. NAFNet không TLC + tile 384 ≈ NAFNet + TLC (−0.030 dB) |

**Mô hình giải thích khớp với cả ba kết quả (vẫn là giả thuyết, chưa chứng minh trực tiếp):** các model (Restormer, NAFNet, MPRNet) có phép gom thống kê toàn cục theo kênh (MDTA / `AdaptiveAvgPool2d(1)` trong channel attention) được train trên patch 128-384 (Restormer) hoặc 256 (NAFNet, MPRNet),
nhưng full-frame test ở 1280×720 làm thống kê đó lệch phân phối train. Cửa sổ nhỏ đưa thống kê về cỡ lúc train (vì vậy NAFNet + TLC ≈ NAFNet + tile 384); gain ở phần trong của tile tăng đều khi tile nhỏ lại (720 → 256: +0.20 → +0.83 dB), còn biên cửa sổ gây thiệt hại
(sát đường nối −1.4 đến −2.4 dB) mà overlap khắc phục; hai lực này cân bằng ở tile 256-384, nên E05 bão hòa. Điều **chưa kiểm chứng**: (i) không có model nào *không có* pooling toàn cục để làm đối chứng thật sự "thuần cục bộ" (nên không loại trừ được "CNN thuần không bị");
(ii) không đo thẳng sự lệch thống kê (ví dụ so thống kê kênh ở train patch vs ảnh đầy đủ); (iii) vì sao Restormer hơi nhạy hơn ở tile 384.

**Giới hạn và lưu ý khi báo cáo:**

- Một checkpoint cho mỗi model, suy luận xác định (kiểm tra: E08 720/0 và E05 720/64, E09 và E05 trên 112 ảnh, E10-MPRNet và E06: trùng 0.000000 dB), nên không có phương sai theo seed; khác biệt được kiểm định ghép cặp theo ảnh (n = 112 hoặc 1111).
  CI là về trung bình trên các ảnh GoPro test, không phải trên nhiều dataset hay nhiều model.
- E08/E08b/E10 chỉ trên **112 ảnh** (CI rộng hơn: ±0.15-0.2 dB cho "so với full-frame"; CI của hiệu giữa hai biến thể hẹp hơn nhiều vì ghép cặp). p-value là hai phía và **chưa hiệu chỉnh** cho việc so nhiều cặp; các kết luận chính có p ≤ 6.2e-4 (thành phần "cửa sổ nhỏ" ở tile 256; còn lại nhỏ hơn nhiều) nên không phụ thuộc vào hiệu chỉnh,
  riêng "Restormer hơn MPRNet +0.136 dB ở tile 384" (p = 0.038) và "NAFNet không TLC tile 384 vs NAFNet TLC" (p = 0.046) là sát ngưỡng và nên đọc là "xấp xỉ".
- "Cửa sổ nhỏ" (E08b) là **cận dưới** của hiệu ứng cửa sổ vì lưới rời nhau còn có thiệt hại ở đường nối và cửa sổ cuối nhỏ (rộng 128 px ở tile 384); chẩn đoán theo khoảng cách chỉ là PSNR gộp theo band, mô tả chứ không phải thí nghiệm can thiệp.
  Tỷ lệ "phần gain do cửa sổ nhỏ" không có CI riêng.
- E05 dùng overlap 32 cho tile 256 (không phải 64). Baseline chạy fp16, Restormer ở E05/E09 chạy fp32 (E05 cho thấy fp16 = fp32 tới 0.0005 dB ở tile 720; chưa kiểm tra riêng ở tile 384). Trong E10 gain của Restormer là tile fp32 so với full-frame fp16.
- **Phần không được log qua `run.sh`:** các phép tính CPU trong `scripts/summarize_p2.py` (kiểm định ghép cặp, phân tích theo khoảng cách tới đường nối từ PNG đã lưu; chạy lại được, in ra `results/P2_*`), và thử nhanh 3 ảnh trước khi chạy (kiểm tra `--last_window` trùng bit với E05, kiểm tra
  đường tiling của baseline) với output ở thư mục tạm. Mọi suy luận GPU tạo số trong bảng đều là attempt `valid=yes` trong `results/experiments.csv`.
