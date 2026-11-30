# E07_gopro_eval_nafnet

## Mục đích
Đánh giá **NAFNet-width64** (Chen et al., ECCV 2022; CNN đơn giản, không hàm kích hoạt phi tuyến, không attention giữa các điểm ảnh) bằng checkpoint GoPro chính thức trên **toàn bộ GoPro test (1111 ảnh)**,
**cùng giao thức với E04/E06** (full-frame, fp16 autocast, PNG → `eval_psnr_ssim.py`). Model ra sau Restormer và mạnh hơn trong bảng của chính paper NAFNet
(33.69 dB / 0.967), dùng làm đối chứng "có cần Transformer/attention không". Tổng hợp: `docs/09_baselines_gopro.md`, `results/P1_baselines_gopro.{csv,md}`.

## Cài đặt
- Model/checkpoint: `scripts/baseline_models.py` (`build_model('nafnet', 'auto', tlc=True)`, `strict=True`). `NAFNet-GoPro-width64.pth` (271 778 961 B, SHA-256 `329d3ab4...`), `gdown` từ Google Drive của tác giả
  (id `1S0PVRbyTakYY9a82kujgZLbMihfNBLfC`, link trong `readme.md` và `docs/GoPro.md` của NAFNet). Repo: `baselines/NAFNet` @ `2b4af71` (không sửa).
  NAFNet và Restormer đều có package tên `basicsr` (code khác nhau): `baseline_models.py` nạp file kiến trúc của NAFNet dưới một package `basicsr` giả tạm rồi trả lại `sys.modules`, không đụng `Restormer/`.
- **Giao thức test của NAFNet (đọc từ `options/test/GoPro/NAFNet-width64.yml`):** `network_g.type: NAFNetLocal`, tức **có TLC** (Test-time Local Converter, Chu et al.: pooling toàn cục trong Simplified Channel Attention
  bị thay bằng pooling cục bộ cỡ cửa sổ ứng với patch train 256×256 → kernel 384 px ở độ phân giải ảnh); ảnh **full-frame, fp32**, `grids: false` (không chia lưới), PSNR/SSIM bằng `basicsr` của NAFNet
  (RGB, `crop_border: 0`, `test_y_channel: false`, SSIM **3D** — cùng cách tính với `ssim_basicsr` của ta). Không có self-ensemble hay trick khác. Do đó **số công bố (33.69 trong paper; 33.7103 / 0.9668 trong bảng của `readme.md`) là NAFNetLocal, full-frame, fp32**.
- Ta chạy đúng thế nhưng **fp16 autocast** (để cùng giao thức với E04/E06) và **TLC bật**: `scripts/test_baseline_deblur.py --model nafnet --tlc --precision fp16`. Pipeline: `/255` → (pad bội số 16, 1280×720 chia hết nên không pad)
  → forward → `clamp` → `img_as_ubyte` → PNG. Kiểm tra fp16 không làm lệch: E07d (fp32, 112 ảnh) khác E07 −0.0003 dB (xem dưới). TLC có/không: E07c.
- Lệnh (xem `command.sh`): `scripts/run.sh -n "..." E07_gopro_eval_nafnet -- env MODEL=nafnet TLC=1 PRECISION=fp16 PAPER_PSNR=33.69 PAPER_SSIM=0.967 bash scripts/baseline_gopro_eval.sh`
- Ảnh output: `baselines/results/E07_gopro_eval_nafnet/2026-11-30_09-01-47/GoPro/` (1111 PNG, không vào git).

## Nhận xét qua các lần chạy
- **2026-11-30_09-01-47 (ok, valid=yes):** 1111 ảnh, tổng 1616 s (suy luận 733 s + đánh giá ~14 phút). Không có lần thất bại.

| | E07 NAFNet-w64 + TLC (full-frame fp16) | Công bố | Δ | E04 Restormer | E06 MPRNet |
|---|---|---|---|---|---|
| PSNR (dB) | **33.710** | 33.69 (paper) / 33.7103 (readme) | +0.020 / **−0.0003** | 32.918 | 32.658 |
| SSIM (b) `basicsr` 3D | **0.9668** | 0.967 / 0.9668 | −0.0002 / **0.0000** | 0.9611 | 0.9589 |
| SSIM (a) `skimage` 2D/kênh | 0.9473 | | | 0.9398 | 0.9362 |
| Params / GFLOPs (256×256) | 67.89 M / 63.05 | | | 26.13 M / 154.9 | 20.13 M / 759.4 |
| s/ảnh / forward | **0,66 s** / 0,60 s | | | 1,41 s / 1,30 s | 1,87 s / 1,81 s |
| VRAM torch allocated / reserved / nvidia-smi | 2,04 GiB / 2,39 GiB / 2613 MiB | | | 4,21 GiB / 5,54 GiB / 5854 MiB | 4,26 GiB / 5,07 GiB / 5359 MiB |

  **Tái lập số của repo NAFNet tới 0.0003 dB và 0.0000 SSIM** (33.7100 vs 33.7103; 0.96681 vs 0.9668), mặc dù ta đổi sang fp16 và đọc/ghi PNG: giao thức + đánh giá của ta tương thích với của NAFNet.
  PSNR theo ảnh: trung bình 33.71, std 2.43, trung vị 33.67, min 24.30 (`GOPR0384_11_05-004081`), max 40.88; gain so với ảnh mờ **+8.07 dB** (Restormer +7.28; MPRNet +7.02). 1 ảnh kém hơn input:
  `GOPR0384_11_00-000087` (25.86 vs 26.02; đây cũng là ảnh có gain thấp nhất của Restormer ở E03).
- **NAFNet (E07) − Restormer (E04), ghép cặp 1111 ảnh:** trung bình **+0.792 dB** (95% CI [+0.731, +0.853], trung vị +0.530), NAFNet tốt hơn ở **968/1111 ảnh (87,1%)**, p_t = 8e-113, p_Wilcoxon = 1e-140.
  Hơn Restormer ở 10/11 sequence (ngoại lệ `GOPR0396_11_00`: −0.14 dB); lớn nhất ở `GOPR0881_11_01` (+1.54), `GOPR0410_11_00` (+1.53), `GOPR0854_11_00` (+1.44), `GOPR0862_11_00` (+1.37).
  **NAFNet − MPRNet:** +1.052 dB (CI [+0.989, +1.115]), tốt hơn 90,5% ảnh. Ngay cả Restormer ở giao thức tiled 720/64 (E03, 33.228) vẫn thấp hơn NAFNet 0.482 dB (CI [0.435, 0.530]; NAFNet tốt hơn 79% ảnh).
- **Độ phức tạp / tốc độ:** NAFNet có **nhiều tham số nhất (67,9 M, 2,6× Restormer)** nhưng **ít FLOPs nhất (63 GFLOPs: 2,5× ít hơn Restormer, 12× ít hơn MPRNet)**, **nhanh nhất (0,66 s/ảnh, 2,1× nhanh hơn Restormer)** và dùng ít VRAM nhất (2,0 GiB allocated, fp32 cũng chỉ 2,06 GiB: vừa 8 GB, không cần fp16).
  Tức NAFNet vừa chính xác hơn vừa rẻ hơn Restormer trên GoPro, nhưng chiếm nhiều bộ nhớ trọng số hơn (68 M tham số).
- **Cảnh báo về TLC:** con số 33.71 là **với TLC**, một mẹo lúc test. Không có TLC, NAFNet trên tập con 112 ảnh thấp hơn 0.549 dB (E07c) nhưng vẫn hơn Restormer full-frame 0.171 dB. Chi tiết, kiểm định: `docs/09_baselines_gopro.md` mục 9.7, `E07c`, `E07d`.
