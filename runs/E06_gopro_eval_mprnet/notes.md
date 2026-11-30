# E06_gopro_eval_mprnet

## Mục đích
Đánh giá **MPRNet** (Zamir et al., CVPR 2021, cùng nhóm tác giả với Restormer; CNN đa tầng 3 stage) bằng checkpoint GoPro chính thức trên **toàn bộ GoPro test (1111 ảnh 1280×720)**,
**cùng giao thức với E04 của Restormer** (full-frame, fp16 autocast, PNG rồi `eval_psnr_ssim.py`). Đây là baseline chính trong bảng của paper Restormer
(MPRNet 32.66 dB / 0.959 trên GoPro). Tổng hợp P1 và so sánh: `docs/09_baselines_gopro.md`, `results/P1_baselines_gopro.{csv,md}`.

## Cài đặt
- Model/checkpoint: `scripts/baseline_models.py` (`build_model('mprnet', 'auto')`, `strict=True`, `torch.load(weights_only=True)`).
  Checkpoint `baselines/MPRNet/Deblurring/pretrained_models/model_deblurring.pth` (80 517 630 B, SHA-256 `70a45be8...`), tải bằng `gdown` từ Google Drive
  của tác giả (id `1QwQUVbk6YVOJViCsOKYNykCsdJSVGRtb`, link trong README của MPRNet). Repo: `baselines/MPRNet` @ `43feb2a` (không sửa).
- Suy luận: `scripts/test_baseline_deblur.py --model mprnet --precision fp16` (full-frame, `--tile 0`), do `scripts/baseline_gopro_eval.sh` gọi.
  Pipeline như `Deblurring/test.py` của MPRNet: `/255` → forward → **`output[0]`** (stage cuối; hai output còn lại là stage trung gian) → `clamp(0,1)` → `img_as_ubyte` → PNG.
  GoPro 1280×720 chia hết cho 8 nên không pad (test.py gốc cũng không pad cho GoPro). Khác `test.py` gốc ở hai điểm: (1) `torch.autocast(float16)` quanh forward (trọng số vẫn fp32);
  (2) không bọc `nn.DataParallel` (một GPU). Giao thức khớp E04: cùng 1111 ảnh, cùng GT, cùng `eval_psnr_ssim.py` (PSNR kiểu MATLAB trên uint8 RGB; SSIM (b) = `basicsr` 3D ≈ MATLAB `ssim`, (a) = `skimage` 2D).
- **Vì sao fp16:** fp32 full-frame bị OOM trên 8 GB (thử 4 ảnh, **không log**: `Tried to allocate 676 MiB`, đã cấp 5,06 GiB / 7,62 GiB), giống Restormer ở E03 attempt 1. Không cần fallback tile vì fp16 vừa (4,26 GiB).
- Lệnh (xem `command.sh`): `scripts/run.sh -n "..." E06_gopro_eval_mprnet -- env MODEL=mprnet PRECISION=fp16 PAPER_PSNR=32.66 PAPER_SSIM=0.959 bash scripts/baseline_gopro_eval.sh`
- Ảnh output: `baselines/results/E06_gopro_eval_mprnet/2026-11-30_08-12-16/GoPro/` (1111 PNG, không vào git).
- Số paper dùng cho `*_delta_vs_paper`: **MPRNet 32.66 dB / 0.959** (paper MPRNet và bảng của Restormer; repo MPRNet không ghi số này).

## Nhận xét qua các lần chạy
- **2026-11-30_08-12-16 (ok, valid=yes):** 1111 ảnh, tổng 2968 s (suy luận 2081 s + đánh giá ~14 phút). Không có lần thất bại.

| | E06 MPRNet (full-frame fp16) | Paper | Δ | E04 Restormer (cùng giao thức) |
|---|---|---|---|---|
| PSNR (dB) | **32.658** | 32.66 | -0.002 | 32.918 |
| SSIM (b) `basicsr` 3D (≈ MATLAB) | **0.9589** | 0.959 | -0.0001 | 0.9611 |
| SSIM (a) `skimage` 2D/kênh | 0.9362 | (không so trực tiếp) | | 0.9398 |
| Params / GFLOPs (256×256, E07b) | 20.13 M / 759.4 | | | 26.13 M / 154.9 |
| s/ảnh (gồm đọc/ghi PNG) / forward | 1,87 s / 1,81 s | | | 1,41 s / 1,30 s |
| VRAM torch allocated / reserved / nvidia-smi | 4,26 GiB / 5,07 GiB / 5359 MiB | | | 4,21 GiB / 5,54 GiB / 5854 MiB |

  **Khớp số paper tới 0.002 dB / 0.0001 SSIM**, tức giao thức full-frame fp16 + đánh giá của ta tái lập được số của tác giả (cũng như Restormer ở E04); không có chênh lệch kiểu "tile cao hơn paper" vì MPRNet chạy full-frame.
  PSNR theo ảnh: trung bình 32.66, std 2.65, trung vị 32.66, min 21.05, max 41.49; gain so với ảnh mờ +7.02 dB (Restormer E04: +7.28). Có **1 ảnh kém hơn input**: `GOPR0384_11_05-004081` (21.05 dB, input 21.58),
  cũng là ảnh khó nhất của Restormer ở E03 (23.25; E04: 27.60) — MPRNet xử lý ảnh này tệ nhất trong ba model (E07 NAFNet: 24.30).
- **Restormer (E04) − MPRNet (ghép cặp 1111 ảnh, `scripts/paired_psnr.py`):** trung bình **+0.260 dB** (std 0.498; 95% CI [+0.231, +0.289]; trung vị +0.218), Restormer tốt hơn ở **909/1111 ảnh (81,8%)**, paired t-test p = 4e-60,
  Wilcoxon p = 9e-93, d_z = 0.52. Restormer hơn MPRNet ở 10/11 sequence (ngoại lệ `GOPR0410_11_00`: -0.03 dB). Nghĩa là paper Restormer (hơn MPRNet 0.26 dB: 32.92 vs 32.66) **được tái lập cả về dấu và độ lớn** trên cùng giao thức.
  Lưu ý Restormer ở giao thức tiled 720/64 (E03) hơn MPRNet full-frame tới +0.57 dB nhưng so sánh đó không cùng giao thức, không dùng làm kết luận.
- **Độ phức tạp:** MPRNet ít tham số nhất (20,1 M) nhưng **tốn FLOPs nhất: 759 GFLOPs, gấp 4,9× Restormer và 12× NAFNet**, vì 3 stage, stage cuối làm việc ở độ phân giải đầy đủ. Chậm hơn Restormer 1,3× dù FLOPs gấp 4,9×
  (conv hiệu quả hơn attention trên GPU).
- Thời gian trên GPU laptop dùng chung, coi là ước lượng (xem `docs/09`). Smoke test 4 ảnh trước khi chạy (không log, output ở thư mục tạm) cho PSNR từng ảnh hợp lý và cùng thứ tự độ lớn với E04.
