# 08. Full-frame fp16 và quét kích thước tile (E04, E05)

Hai thí nghiệm tiếp theo của [E03](07_eval_gopro_pretrained.md), cùng checkpoint `motion_deblurring.pth` trên GoPro test (1280×720), để kiểm tra giả thuyết:
*tiled 720/64 (33.228 dB) cao hơn paper (32.92 dB) là do tiling*, vì attention theo kênh (MDTA) của Restormer gom thống kê trên toàn bộ vùng đầu vào, trong khi model train trên patch 128-384
(cùng ý tưởng với TLC, Chu et al., ECCV 2022). Quy ước log/attempt: [00](00_logging.md). Ghi chú chi tiết: `runs/E04_gopro_eval_fullframe_fp16/notes.md`, `runs/E05_gopro_tile_sweep/notes.md`.

| Experiment | Việc làm | Dữ liệu |
|---|---|---|
| `E04_gopro_eval_fullframe_fp16` | full-frame (không tiling), fp16 autocast, giao thức gần paper nhất mà vừa 8 GB | toàn bộ 1111 ảnh |
| `E05_gopro_tile_sweep` | tile 256 / 384 / 512 / 720 (fp32), tile 720 fp16, full-frame fp16; 6 attempt | tập con 112 ảnh (mỗi ảnh thứ 10) |

## 8.1. Scripts (mở rộng từ E03, không nhân bản)

| Script | Thay đổi / việc làm |
|---|---|
| `scripts/test_motion_deblur_tiled.py` | Thêm `--precision fp32\|fp16` (autocast fp16 quanh forward, trọng số vẫn fp32), `--full_frame` (một forward cho cả ảnh đã pad bội số 8, như `test.py`), `--file_list` (chỉ xử lý các ảnh trong danh sách), `--timing_json` (thời gian vòng lặp ảnh, số cửa sổ/ảnh). Mặc định giữ nguyên hành vi E03 (đã kiểm tra: PSNR 3 ảnh thử trùng E03 tới 6 chữ số) |
| `scripts/eval_psnr_ssim.py` | Thêm `--file_list`: chỉ đánh giá các ảnh trong danh sách (thư mục pred/gt/input có thể nhiều ảnh hơn) |
| `scripts/e03_gopro_eval.sh` | Thêm mode `fullframe`; biến môi trường `PRECISION` (fp32/fp16) và `FILE_LIST`; `metrics.json` có thêm `mode, tile, overlap, precision, s_per_image, forward_s_per_image, windows_per_image`, `peak_vram_*` |
| `scripts/e05_tile_sweep.sh` | Chạy 6 attempt của E05 tuần tự (mỗi attempt qua `run.sh`); nhận danh sách `<mode>:<tile>:<overlap>:<precision>` để chạy lại riêng từng cấu hình |
| `scripts/paired_psnr.py` | So sánh ghép cặp PSNR từng ảnh của hai `per_image.csv` (mean, std, CI 95%, tỷ lệ ảnh tốt hơn, paired t-test, Wilcoxon) |
| `scripts/summarize_e05.py` | Đọc mọi attempt `valid=yes` của E05 → `results/E05_tile_sweep.{csv,png}`, `results/E05_paired_tests.csv`, in kiểm định ghép cặp và kiểm tra nhất quán với E03/E04 |

Định nghĩa thời gian: `s_per_image` = trung bình thời gian vòng lặp ảnh trong script (đọc, pad, forward các cửa sổ, trộn, ghi PNG), không tính nạp model;
`forward_s_per_image` = chỉ forward; `inference_wall_s_per_image` = cả process kể cả khởi động (định nghĩa dùng ở E03).
VRAM: `peak_vram_torch_allocated_mib` / `_reserved_mib` (đỉnh của torch) và `peak_vram_nvidia_smi_mib` (lấy mẫu 250 ms, gồm CUDA context ~0,2 GiB).

## 8.2. Lệnh chạy

```bash
cd ~/DiHoc/CV/BTL
conda activate restormer

# E04: full-frame fp16, 1111 ảnh (~41 phút: suy luận 26 + đánh giá 14)
scripts/run.sh -C Restormer/Motion_Deblurring \
    -n "full-frame (no tiling) inference, fp16 autocast, all 1111 images; ..." \
    E04_gopro_eval_fullframe_fp16 -- env PRECISION=fp16 bash ../../scripts/e03_gopro_eval.sh fullframe

# E05: tập con mỗi ảnh thứ 10 (112 ảnh), 6 attempt tuần tự (~45 phút)
ls Restormer/Motion_Deblurring/Datasets/test/GoPro/input | sort -V | sed 's/\.png$//' | awk 'NR%10==1' \
    > runs/E05_gopro_tile_sweep/subset_files.txt          # chỉ số 0,10,...,1110 -> 112 ảnh (không phải 111)
scripts/e05_tile_sweep.sh                                # hoặc chỉ một cấu hình: scripts/e05_tile_sweep.sh tiled:512:64:fp32

# tổng hợp E05 + hình + kiểm định ghép cặp
python scripts/summarize_e05.py

# E04 vs E03 từng ảnh trên cả 1111 ảnh
python scripts/paired_psnr.py runs/E04_gopro_eval_fullframe_fp16/2026-11-29_22-10-03/per_image.csv \
    runs/E03_gopro_eval_pretrained/2026-11-29_17-43-43/per_image.csv
```

Một attempt E05 tương đương: `scripts/run.sh -C Restormer/Motion_Deblurring -n "tile 256, overlap 32, fp32; ..." E05_gopro_tile_sweep -- env TILE=256 OVERLAP=32 PRECISION=fp32 FILE_LIST=<đường dẫn tuyệt đối subset_files.txt> bash ../../scripts/e03_gopro_eval.sh tiled`.

Ảnh output: `Restormer/Motion_Deblurring/results/<EXP_ID>/<attempt>/GoPro/` (E04: 1,4 GB; mỗi attempt E05: 112 ảnh). **Ở E05 vẫn lưu PNG** (không dùng phương án tính metric trong bộ nhớ) nên metric tính từ chính file PNG, như E03/E04.
Trước khi chạy, các script mới được thử trên 3 ảnh (không log, output ở thư mục tạm): tile 720 fp32 trùng PSNR từng ảnh của E03.
Vì `.gitignore` có `*.png`, đã thêm ngoại lệ `!results/*.png` để hình tổng hợp `results/E05_tile_sweep.png` được theo dõi (ảnh output trong `Restormer/` vẫn không vào git).

## 8.3. Các attempt

| Experiment | Attempt | Cấu hình | valid | Thời gian |
|---|---|---|---|---|
| E04 | `2026-11-29_22-10-03` | full-frame fp16, 1111 ảnh | yes | 2433 s (suy luận 1566 s) |
| E05 | `2026-11-29_22-50-50` | tile 256, overlap 32, fp32 | yes | 543 s |
| E05 | `2026-11-29_22-59-56` | tile 384, overlap 64, fp32 | yes | 630 s |
| E05 | `2026-11-29_23-10-29` | tile 512, overlap 64, fp32 | yes | 577 s |
| E05 | `2026-11-29_23-20-09` | tile 720, overlap 64, fp32 | yes | 427 s |
| E05 | `2026-11-29_23-27-20` | tile 720, overlap 64, fp16 | yes | 264 s |
| E05 | `2026-11-29_23-31-47` | full-frame, fp16 | yes | 248 s |

Không có attempt thất bại. Hai kiểm tra nhất quán trên 112 ảnh: PSNR từng ảnh của E05 tile 720/64 fp32 trùng E03, và của E05 full-frame fp16 trùng E04, sai khác lớn nhất 0.000000 dB.

## 8.4. Kết quả E04: full-frame fp16, 1111 ảnh

| Metric | E04 full-frame fp16 | E03 tiled 720/64 fp32 | Paper | E04 - E03 | E04 - Paper |
|---|---|---|---|---|---|
| PSNR (dB) | **32.918** | 33.228 | 32.92 | -0.310 | -0.002 |
| SSIM (b) `basicsr` 3D (≈ MATLAB) | **0.9611** | 0.9633 | 0.961 | -0.0021 | +0.0001 |
| SSIM (a) `skimage` 2D/kênh | 0.9398 | 0.9430 | không so trực tiếp | -0.0032 | |
| Input (ảnh mờ) PSNR / SSIM(b) | 25.640 / 0.8597 | 25.640 / 0.8597 | | | |

Tốc độ / VRAM (RTX 4060 Laptop 8 GB):

| | E04 full-frame fp16 | E03 tiled 720 fp32 |
|---|---|---|
| Mỗi ảnh (gồm đọc/ghi PNG) | 1,41 s (forward 1,30 s) | 2,99 s (forward 2,88 s) |
| VRAM đỉnh torch allocated / reserved | 4,21 GiB / 5,54 GiB | 4,49 GiB / 6,05 GiB |
| VRAM đỉnh `nvidia-smi` | 5854 MiB | 6368 MiB |

So sánh ghép cặp E04 - E03 (PSNR từng ảnh, cả 1111 ảnh): trung bình **-0.310 dB** (std 0.458; 95% CI [-0.337, -0.283]; trung vị -0.188), E04 tốt hơn ở **67/1111 ảnh (6,0%)**,
paired t-test p = 5e-93, Wilcoxon p = 4e-160. Âm ở cả 11 sequence (từ -0.03 ở `GOPR0396_11_00` đến -0.69 ở `GOPR0854_11_00`). Ảnh có PSNR thấp nhất của E03 (`GOPR0384_11_05-004081`, 23.25 dB)
là ảnh được lợi nhiều nhất từ full-frame (+4.35 dB), và ngược lại `GOPR0854_11_00-000080` mất 3.32 dB, tức tác động theo từng ảnh khá rộng.

**Nhất quán với probe 12 ảnh của E03 (không log):** trên đúng 12 ảnh đó (mỗi ảnh thứ 93), E04 cho **32.756** dB (probe: 32.756, trùng tới 3 chữ số thập phân) còn E03 cho 33.083, tức -0.327 dB;
trên toàn bộ 1111 ảnh chênh -0.310 dB. Probe không bị lệch.

## 8.5. Kết quả E05: quét tile, tập con 112 ảnh

Tập con: mỗi ảnh thứ 10 của danh sách test sort tự nhiên (chỉ số 0, 10, ..., 1110, **112 ảnh**), file `runs/E05_gopro_tile_sweep/subset_files.txt`, dùng chung cho mọi cấu hình.
Do tập con khác toàn bộ test set nên PSNR thấp hơn khoảng 0,1 dB (tile 720: 33.115 vs 33.228; full-frame: 32.828 vs 32.918): **chỉ so các cấu hình với nhau, không so với paper**.

| Cấu hình | Cửa sổ/ảnh | PSNR (dB) | Δ vs full-frame fp16 | SSIM (b) | SSIM (a) | s/ảnh | forward s/ảnh | VRAM torch alloc (GiB) | VRAM nvidia-smi (MiB) |
|---|---|---|---|---|---|---|---|---|---|
| tile 256 / ov 32, fp32 | 24 | 33.493 | +0.665 | 0.9641 | 0.9446 | 3.98 | 3.87 | 0.67 | 1084 |
| tile 384 / ov 64, fp32 | 12 | **33.504** | +0.676 | **0.9642** | 0.9448 | 4.75 | 4.64 | 1.36 | 2070 |
| tile 512 / ov 64, fp32 | 6 | 33.416 | +0.588 | 0.9641 | 0.9443 | 4.33 | 4.22 | 2.33 | 3367 |
| tile 720 / ov 64, fp32 | 2 | 33.115 | +0.287 | 0.9618 | 0.9411 | 3.00 | 2.90 | 4.48 | 6368 |
| tile 720 / ov 64, fp16 | 2 | 33.115 | +0.287 | 0.9618 | 0.9411 | 1.55 | 1.44 | 2.45 | 3461 |
| full-frame, fp16 | 1 | 32.828 | 0 | 0.9602 | 0.9385 | 1.40 | 1.30 | 4.21 | 5853 |
| (input mờ) | | 25.488 | | 0.8583 | 0.7886 | | | | |

Bảng đầy đủ (có std, `input_psnr`, VRAM reserved, attempt): `results/E05_tile_sweep.csv`. Hình (PSNR theo tile, full-frame là điểm riêng + đường tham chiếu; subplot thứ hai là s/ảnh):

![E05: PSNR và thời gian theo kích thước tile](../results/E05_tile_sweep.png)

Kích thước tile 384/64 theo chiều cao 720 cho cửa sổ ở y = 0, 320, 336 (hai cửa sổ cuối gần trùng nhau) vì cửa sổ cuối được dịch lùi chạm biên; do đó overlap danh nghĩa không bằng vùng chồng thực tế
và số pixel xử lý khác nhau giữa các tile (256: 1,57 M; 384: 1,77 M; 512: 1,57 M; 720: 1,04 M; full: 0,92 M pixel/ảnh).

### Kiểm định ghép cặp (PSNR từng ảnh, d = A - B, n = 112; `results/E05_paired_tests.csv`)

| A vs B | mean d (dB) | std d | 95% CI | A tốt hơn | t-test p | Wilcoxon p |
|---|---|---|---|---|---|---|
| **tile 384/64 fp32 (tốt nhất) vs full-frame fp16** | **+0.676** | 0.885 | [+0.511, +0.842] | **107/112 (95,5%)** | 8.4e-13 | 1.9e-17 |
| tile 256/32 fp32 vs full-frame fp16 | +0.665 | 1.087 | [+0.462, +0.869] | 101/112 (90,2%) | 2.6e-9 | 3.5e-14 |
| tile 512/64 fp32 vs full-frame fp16 | +0.588 | 0.743 | [+0.449, +0.728] | 109/112 (97,3%) | 1.8e-13 | 1.6e-18 |
| tile 720/64 fp32 vs full-frame fp16 | +0.287 | 0.577 | [+0.179, +0.395] | 103/112 (92,0%) | 6.9e-7 | 2.4e-17 |
| tile 720/64 fp16 vs full-frame fp16 (cùng độ chính xác) | +0.287 | 0.575 | [+0.179, +0.395] | 103/112 (92,0%) | 6.5e-7 | 2.5e-17 |
| tile 720 fp32 vs tile 720 fp16 (cùng tiling) | -0.0000 | 0.0025 | [-0.0005, +0.0005] | 68/112 | 0.98 | 0.052 |
| tile 256 vs 384 (fp32) | -0.011 | 0.412 | [-0.088, +0.066] | 48/112 | 0.78 | 0.23 |
| tile 384 vs 512 (fp32) | +0.088 | 0.365 | [+0.019, +0.156] | 91/112 | 0.012 | 8.1e-10 |
| tile 512 vs 720 (fp32) | +0.301 | 0.300 | [+0.245, +0.358] | 109/112 (97,3%) | 1.2e-18 | 7.6e-20 |

p-value hai phía, chưa hiệu chỉnh cho việc so nhiều cặp. Tile 384 được chọn là "tốt nhất" sau khi xem kết quả trên chính tập con này; tuy nhiên mọi tile ≤ 512 đều hơn full-frame rõ rệt nên việc chọn không đổi kết luận.

## 8.6. Nhận xét

- **E04 (full-frame fp16) = 32.918 dB / SSIM(b) 0.9611, trùng paper (32.92 / 0.961) tới ±0.002 dB.** Còn tiled 720/64 của E03 cao hơn 0,31 dB. Kết quả phù hợp với việc paper đánh giá full-frame.
  Không nên viết "tái lập chính xác": ta không có MATLAB và không chạy được fp32 full-frame, nên chênh lệch cỡ 0,00x dB có thể chỉ là ngẫu nhiên.
- **Gain của tiling là hệ thống, không phải do vài ảnh:** trên 112 ảnh, tile 384/64 hơn full-frame fp16 trung bình **+0.68 dB** (CI 95% [+0.51, +0.84]) và tốt hơn ở 107/112 ảnh (95,5%); tile 720/64
  hơn +0.29 dB ở 92% ảnh, khớp với chênh 0,31 dB trên 1111 ảnh của E04 vs E03 (tốt hơn ở 94% ảnh). SSIM cũng tăng theo cùng chiều.
- **Tile càng nhỏ càng tốt, rồi bão hòa:** full-frame 32.83 → 720: 33.11 → 512: 33.42 → 384: 33.50 ≈ 256: 33.49 (256 vs 384 không phân biệt được: -0.011 dB, p = 0.78). Phù hợp với giả thuyết
  train/test mismatch của MDTA (cửa sổ test càng gần cỡ patch train 128-384 càng tốt), nhưng **đây là giả thuyết, chưa được chứng minh**.
- **Độ chính xác không phải nguyên nhân:** tile 720 fp16 và fp32 giống nhau tới 0,0005 dB (CI), trong khi fp16 nhanh ~1,9× (1,55 vs 3,00 s/ảnh) và dùng ít VRAM hơn (2,45 vs 4,48 GiB). Vậy chênh E04 vs E03 là do tiling, không phải do fp16.
  Giữa full-frame fp16 và tile 720 fp16 (cùng precision) vẫn cách +0.287 dB, 92% ảnh.
- **Yếu tố gây nhiễu chưa tách được:** khi tile nhỏ đi, độ phủ trung bình mỗi pixel tăng (full 1,0×; tile 720 1,12×; tile 512 và 256 ~1,7×; tile 384 ~1,9×) vì các cửa sổ chồng nhau và được trộn,
  tương đương một dạng ensemble khi test; biên cửa sổ cũng thấy ngữ cảnh reflect/zero. Số liệu này chưa tách được "cửa sổ nhỏ hơn" khỏi "trung bình nhiều dự đoán". Thí nghiệm đối chứng đề xuất (đã làm ở E08/E08b, xem [10](10_tile_ablation.md)): tile 256/384/512 với overlap 0,
  hoặc TLC thực sự (thống kê toàn cục tính trên toàn ảnh, dùng cho từng cửa sổ).
- **Tốc độ / VRAM:** thời gian xấp xỉ tỷ lệ với số pixel được xử lý (kể cả vùng chồng). fp32 tile 720 (1,04 M px) 3,00 s; tile 512 (1,57 M px) 4,33 s; tile 384 (1,77 M px) 4,75 s; tile 256 (1,57 M px) 3,98 s.
  VRAM giảm mạnh theo tile (0,67 GiB ở tile 256, 4,48 GiB ở tile 720 fp32). fp16 cho thời gian gần full-frame (tile 720 fp16: 1,55 s; full-frame fp16: 1,40 s). Chưa chạy tile ≤ 512 ở fp16; vì fp16 không đổi PSNR ở tile 720
  nên có thể kỳ vọng tile 384 fp16 nhanh ~2× với PSNR tương đương, nhưng đó là suy luận, chưa đo.
- **Khi báo cáo:** số để so với paper là **E04** (full-frame fp16: 32.918 dB / 0.9611; nói rõ fp16 autocast vì fp32 OOM 8 GB). Kết quả E03 (33.228 dB) và tile 384 (+0.68 dB trên tập con 112 ảnh) cần ghi rõ là
  "tiled" và là cải thiện ở thời điểm test, không phải model tốt hơn paper. Tile 384 chưa được chạy trên cả 1111 ảnh *tại thời điểm viết mục này*; đã chạy ở E09 (33.641 dB, +0.723 dB so với full-frame), xem [10](10_tile_ablation.md).
- Thời gian chạy trên GPU laptop dùng chung, mỗi attempt chạy tuần tự nhưng không kiểm soát nhiệt độ/xung nhịp: coi là ước lượng (E05 tile 720 fp32 2,99-3,00 s/ảnh trùng E03 2,99 s/ảnh, full-frame fp16 1,40 s trùng E04 1,41 s).
