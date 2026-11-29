# 07. Đánh giá checkpoint pretrained trên GoPro test (E03)

Experiment `E03_gopro_eval_pretrained`: chạy `motion_deblurring.pth` (checkpoint chính thức, xem [06](06_checkpoints.md)) trên toàn bộ
GoPro test (1111 ảnh 1280×720, xem [03](03_prepare_gopro.md)) và tính PSNR/SSIM so với paper (**32.92 dB / 0.961**).
Quy ước log/attempt: [00](00_logging.md). Ghi chú chi tiết: `runs/E03_gopro_eval_pretrained/notes.md`.

## 7.1. Scripts

| Script | Việc làm |
|---|---|
| `scripts/e03_gopro_eval.sh` | Driver: suy luận + đo thời gian/VRAM + tính metric, **trong cùng một attempt**. Tham số `full` hoặc `tiled` |
| `scripts/test_motion_deblur_tiled.py` | Như `Motion_Deblurring/test.py` nhưng chia tile chồng lấn rồi trộn (`--tile`, `--tile_overlap`) |
| `scripts/gpu_stats_wrapper.py` | Chạy script bất kỳ (không sửa nó), đo thời gian forward của `Restormer` và VRAM đỉnh của torch → `gpu_stats.json` |
| `scripts/eval_psnr_ssim.py` | Tính PSNR/SSIM từng ảnh, ghi `per_image.csv` + `metrics.json` (dùng lại cho các experiment sau) |
| `scripts/probe_fullframe_amp_vs_tiled.py` | Probe nhỏ, **không log**, so full-frame (fp16/bf16) với tiled trên 12 ảnh (xem 7.5) |

### `eval_psnr_ssim.py`

```bash
python scripts/eval_psnr_ssim.py --pred_dir <ảnh dự đoán> --gt_dir <ảnh GT> [--input_dir <ảnh mờ>] [--out_dir $RUN_DIR] [--workers 6]
```

- **PSNR** kiểu MATLAB: uint8 RGB, MSE trên mọi pixel và mọi kênh, `10*log10(255²/MSE)`.
- **SSIM (a) `ssim_skimage`**: `structural_similarity(gt, pred, channel_axis=2, data_range=255, gaussian_weights=True, sigma=1.5, use_sample_covariance=False)`
  (SSIM 2D từng kênh rồi lấy trung bình).
- **SSIM (b) `ssim_basicsr`**: `basicsr.metrics.calculate_ssim(pred, gt, crop_border=0, test_y_channel=False)`. Bản trong repo Restormer đã bị
  sửa thành **SSIM 3D** (Gaussian 11×11×11 trên khối H×W×3, replicate padding) để khớp `ssim` của MATLAB trên ảnh RGB, và **bắt buộc có GPU**
  (`.cuda()` cứng trong code), nên phần này chạy tuần tự ở process chính (~0,3 s/lần gọi). `--skip_basicsr` để bỏ qua.
- Có `--input_dir` thì tính thêm metric của ảnh mờ so với GT (baseline identity: `input_psnr`, `input_ssim_*`, `psnr_gain`).
- Kiểm tra: danh sách file pred/GT/input phải trùng khớp (theo tên bỏ đuôi), pred và GT phải cùng shape (assert).
- Tối đa 6 process (RAM chỉ 14 GB). Phần PSNR + SSIM skimage ~3 phút, phần SSIM basicsr ~10 phút cho 1111 ảnh × 2.
- Nếu có ảnh MSE=0 (PSNR = inf) thì loại khỏi trung bình và đếm vào `n_inf_psnr` (MATLAB sẽ trả Inf); ở đây không có ảnh nào như vậy.

## 7.2. Lệnh chạy

Attempt 1: `test.py` nguyên bản, full-frame fp32 (kết quả: **OOM**, attempt `valid=no`):

```bash
cd ~/DiHoc/CV/BTL
conda activate restormer
scripts/run.sh -C Restormer/Motion_Deblurring -n "full-resolution 1280x720 inference with unchanged test.py, fp32, no tiling" \
    E03_gopro_eval_pretrained -- bash ../../scripts/e03_gopro_eval.sh full
```

Attempt 2: tiled (tile 720, overlap 64), cùng experiment, attempt mới:

```bash
scripts/run.sh -C Restormer/Motion_Deblurring -n "tiled inference (tile 720, overlap 64, linear blending) because full 1280x720 frame OOMs on 8GB" \
    E03_gopro_eval_pretrained -- bash ../../scripts/e03_gopro_eval.sh tiled
# đổi tile: TILE=512 OVERLAP=48 scripts/run.sh ... (nhưng đó là cấu hình khác, nên tạo experiment mới, xem 00)
```

Chạy xong có:
- `runs/E03_gopro_eval_pretrained/<attempt>/{metrics.json, per_image.csv, gpu_stats.json, extra.json, vram_samples.csv, stdout.log, ...}`
- Ảnh output: `Restormer/Motion_Deblurring/results/E03_gopro_eval_pretrained/<attempt>/GoPro/` (1,4 GB).

Tính lại metric từ ảnh đã có (không chạy lại model):

```bash
cd ~/DiHoc/CV/BTL
D=Restormer/Motion_Deblurring
python scripts/eval_psnr_ssim.py --pred_dir $D/results/E03_gopro_eval_pretrained/2026-11-29_17-43-43/GoPro \
    --gt_dir $D/Datasets/test/GoPro/target --input_dir $D/Datasets/test/GoPro/input --out_dir /tmp/eval_check
```

## 7.3. Các attempt

| Attempt | Cấu hình | Trạng thái | valid | Thời gian |
|---|---|---|---|---|
| `2026-11-29_17-40-55` | `test.py` nguyên bản, full-frame fp32 | **failed** (CUDA OOM ở ảnh 0/1111) | no | 4 s |
| `2026-11-29_17-43-43` | tiled 720 / overlap 64, fp32 | ok | **yes** | 4182 s (suy luận 3325 s + đánh giá) |

OOM: `Tried to allocate 898 MiB ... 6.35 GiB is allocated by PyTorch` trên GPU 7,62 GiB, tại `F.gelu(x1) * x2` (FeedForward của Restormer).
Một khung 1280×720 fp32 không vừa 8 GB, kể cả khi chỉ suy luận.

Tiling: `tile=720` ⇒ mỗi ảnh chia 2 tile 720×720 (x = 0 và x = 560; vùng chồng thực tế 160 px), trọng số trộn tuyến tính trong vùng chồng,
chuẩn hoá theo pixel. Đã kiểm tra: với "model" là hàm đồng nhất, ảnh ghép lại giống hệt ảnh gốc (sai số 1e-7) cho nhiều cấu hình tile.

## 7.4. Kết quả (attempt `2026-11-29_17-43-43`, 1111 ảnh)

| Metric | Pretrained (ours, tiled 720/64) | Paper | Δ | Baseline input (mờ) |
|---|---|---|---|---|
| PSNR (dB) | **33.228** | 32.92 | +0.31 | 25.640 |
| SSIM (b) `basicsr` 3D (≈ MATLAB) | **0.9633** | 0.961 | +0.002 | 0.8597 |
| SSIM (a) `skimage` 2D/kênh | 0.9430 | 0.961 | không so trực tiếp | 0.7903 |

- Cải thiện so với ảnh mờ: **+7.59 dB**, SSIM(a) +0.153. Không ảnh nào kém hơn input (gain từ +0.46 đến +13.60 dB, trung vị +7.80).
- PSNR từng ảnh: std 2.54, min 23.25, trung vị 33.23, max 41.25; 111/1111 ảnh dưới 30 dB.
- Hai SSIM Python lệch nhau 0,02 do khác định nghĩa (2D từng kênh vs 3D). Con số 0,9633 gần paper hơn, và đúng với ý đồ của code `basicsr` trong repo
  (khớp MATLAB); **không có MATLAB trên máy nên chưa kiểm chứng**. Khi báo cáo cần ghi rõ dùng SSIM nào.

Tốc độ và VRAM (RTX 4060 Laptop 8 GB, fp32, tile 720):

| | Giá trị |
|---|---|
| Thời gian suy luận tổng (gồm đọc/ghi PNG) | 3325 s (55,4 phút) |
| Mỗi ảnh | 2,99 s (wall); 2,88 s chỉ forward = 2 tile × 1,44 s |
| VRAM đỉnh (torch allocated / reserved) | 4,49 GiB / 6,05 GiB |
| VRAM đỉnh (`nvidia-smi`, gồm CUDA context) | 6368 MiB |
| Đánh giá (PSNR + 2 SSIM, cả ảnh dự đoán lẫn input) | ~14 phút |

Theo sequence (11 sequence trong test set):

| Sequence | Số ảnh | Input PSNR | PSNR | Gain | SSIM (a) | SSIM (b) |
|---|---|---|---|---|---|---|
| GOPR0384_11_00 | 100 | 28.44 | 35.41 | +6.97 | 0.9593 | 0.9716 |
| GOPR0384_11_05 | 100 | 27.61 | 33.68 | +6.06 | 0.9546 | 0.9707 |
| GOPR0385_11_01 | 100 | 26.43 | 34.58 | +8.15 | 0.9502 | 0.9666 |
| GOPR0396_11_00 | 100 | 29.75 | 33.52 | +3.77 | 0.9611 | 0.9813 |
| GOPR0410_11_00 | 134 | 26.35 | 32.25 | +5.90 | 0.9329 | 0.9439 |
| GOPR0854_11_00 | 100 | 23.36 | 31.76 | +8.40 | 0.9246 | 0.9470 |
| GOPR0862_11_00 | 77 | 22.91 | 30.93 | +8.03 | 0.9241 | 0.9468 |
| GOPR0868_11_00 | 100 | 22.74 | 32.20 | +9.46 | 0.9408 | 0.9717 |
| GOPR0869_11_00 | 100 | 24.91 | 32.55 | +7.65 | 0.9265 | 0.9623 |
| GOPR0871_11_00 | 100 | 22.96 | 32.04 | +9.09 | 0.9272 | 0.9560 |
| GOPR0881_11_01 | 100 | 25.73 | 36.41 | +10.68 | 0.9707 | 0.9808 |

Ảnh để phân tích lỗi (theo PSNR gain so với input):

| 5 ảnh gain thấp nhất | PSNR (input → pred) | Gain | 5 ảnh gain cao nhất | PSNR (input → pred) | Gain |
|---|---|---|---|---|---|
| `GOPR0384_11_00-000087` | 26.02 → 26.49 | +0.46 | `GOPR0881_11_01-000204` | 21.91 → 35.51 | +13.60 |
| `GOPR0396_11_00-000097` | 37.77 → 38.36 | +0.59 | `GOPR0881_11_01-000229` | 22.64 → 35.99 | +13.35 |
| `GOPR0384_11_00-000064` | 33.61 → 34.60 | +0.99 | `GOPR0881_11_01-000236` | 23.39 → 36.50 | +13.11 |
| `GOPR0396_11_00-000085` | 35.24 → 36.41 | +1.17 | `GOPR0881_11_01-000285` | 23.82 → 36.90 | +13.07 |
| `GOPR0410_11_00-000167` | 25.80 → 27.30 | +1.50 | `GOPR0881_11_01-000241` | 23.69 → 36.75 | +13.05 |

PSNR tuyệt đối thấp nhất: `GOPR0384_11_05-004081` (23.25 dB, gain +1.67), `GOPR0854_11_00-000027` (25.47), `GOPR0854_11_00-000091` (25.84).

## 7.5. Nhận xét

- **Cần tiling:** full-frame fp32 không chạy được trên 8 GB (OOM), nên kết quả hợp lệ là tiled 720/64, không phải đúng cách paper đánh giá.
- **PSNR 33.23 dB cao hơn paper 0,31 dB, nhưng không nên kết luận "vượt paper".** Attention của Restormer là "transposed" (theo kênh) nên thống kê
  toàn cục phụ thuộc kích thước vùng đưa vào; model được train trên patch 128-384, nên tile nhỏ hơn khung hình đầy đủ có thể có lợi.
  Bằng chứng gián tiếp (probe **không log**, 12 ảnh, `scripts/probe_fullframe_amp_vs_tiled.py`, chạy từ `Restormer/Motion_Deblurring`):

  | Cấu hình (12 ảnh, mỗi ảnh thứ 93) | PSNR TB |
  |---|---|
  | tiled 720/64, fp32 (kết quả E03) | 33.083 |
  | full-frame, fp16 autocast (~4,3 GiB, vừa 8 GB) | 32.756 |
  | full-frame, bf16 autocast | 32.752 |

  Full-frame thấp hơn tiled ~0,33 dB, đúng bằng độ chênh với paper (fp16 ≈ bf16 nên không phải do độ chính xác số). Probe 3 ảnh khác: tile 512/overlap 48 = 31.92 dB,
  tile 720/overlap 64 = 31.55 dB (tile nhỏ hơn tốt hơn nữa). Cần chạy full-frame fp16 trên cả 1111 ảnh (experiment mới) để khẳng định. **Đã làm ở E04/E05, xem [08](08_eval_fullframe_and_tile_sweep.md):** full-frame fp16 trên 1111 ảnh = 32.918 dB / 0.9611 (khớp paper).
  Nếu báo cáo, ghi rõ "tiled 720×720, overlap 64".
- **SSIM:** dùng `ssim_basicsr` (3D) để so với paper, `ssim_skimage` chỉ để tham khảo / dùng chung với các experiment sau cho nhất quán.
- **Ảnh gain thấp** (`0384_11_00-000087`, `0396_11_00-000097`, ...) là ảnh vốn ít mờ (input PSNR cao; tương quan input PSNR - gain = -0,65). Bản đồ lỗi của
  `0384_11_00-000087` và `0410_11_00-000167` cho thấy lỗi còn lại tập trung ở các cạnh sắc trên toàn ảnh dù mờ chuyển động đã được khử. Giả thuyết:
  sai lệch căn chỉnh dưới pixel giữa GT và khung mờ, không phải model thất bại (chưa kiểm chứng).
- Ảnh output được giữ ở `Restormer/Motion_Deblurring/results/` (không vào git, 1,4 GB). Chỉ `runs/` (metrics, per_image.csv, log) và `scripts/` vào git.
