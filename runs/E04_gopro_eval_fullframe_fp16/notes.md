# E04_gopro_eval_fullframe_fp16

## Mục đích
Chạy checkpoint pretrained `motion_deblurring.pth` trên **toàn bộ GoPro test (1111 ảnh)** theo cách **gần giao thức của paper nhất mà vừa 8 GB**:
suy luận **full-frame (không tiling)**, một lần forward cho cả khung 1280×720, nhưng dưới **fp16 autocast** (fp32 full-frame bị OOM, xem E03 attempt 1).
Đây là phép kiểm chứng giả thuyết rút ra từ E03: kết quả tiled 720/64 (33.228 dB) cao hơn paper (32.92 dB) 0,31 dB là do tiling (đổi thống kê toàn cục của
attention kênh MDTA so với lúc train trên patch 128-384), chứ không phải do model "tốt hơn paper". Probe 12 ảnh không log của E03 cho full-frame fp16 = 32.756 vs
tiled 33.083 (-0,33 dB). Hướng dẫn và bảng đầy đủ: `docs/08_eval_fullframe_and_tile_sweep.md`.

## Cài đặt
- Suy luận: `scripts/test_motion_deblur_tiled.py --full_frame --precision fp16` (cùng pipeline với `test.py`: `/255`, reflect-pad lên bội số 8
  (với 1280×720 thì không pad gì vì đã chia hết cho 8), `model(x)`, bỏ pad, `clamp(0,1)`, `img_as_ubyte`, lưu PNG). Khác `test.py` ở đúng hai điểm:
  (1) `torch.autocast('cuda', dtype=torch.float16)` quanh forward (trọng số vẫn fp32); (2) không bọc `nn.DataParallel` (1 GPU nên không đổi số học).
- Driver: `scripts/e03_gopro_eval.sh fullframe` với `PRECISION=fp16`; đánh giá `scripts/eval_psnr_ssim.py` (có `--input_dir`), toàn bộ 1111 ảnh, giống hệt E03.
- Lệnh (xem `command.sh`): `scripts/run.sh -C Restormer/Motion_Deblurring -n "..." E04_gopro_eval_fullframe_fp16 -- env PRECISION=fp16 bash ../../scripts/e03_gopro_eval.sh fullframe`
- Ảnh output: `Restormer/Motion_Deblurring/results/E04_gopro_eval_fullframe_fp16/2026-11-29_22-10-03/GoPro/` (1,4 GB, không vào git).
- Thời gian/VRAM đo như E03: `gpu_stats_wrapper.py` (forward + peak VRAM torch), `nvidia-smi` lấy mẫu mỗi 250 ms (peak gồm CUDA context).

## Nhận xét qua các lần chạy
- **2026-11-29_22-10-03 (ok, valid=yes):** 1111 ảnh, tổng 2433 s (suy luận 1566 s + đánh giá ~14 phút). Không có lần thất bại nào.

| | E04: full-frame fp16 | E03: tiled 720/64 fp32 | Paper | E04 - E03 | E04 - Paper |
|---|---|---|---|---|---|
| PSNR (dB) | **32.918** | 33.228 | 32.92 | -0.310 | -0.002 |
| SSIM (b) `basicsr` 3D (≈ MATLAB) | **0.9611** | 0.9633 | 0.961 | -0.0021 | +0.0001 |
| SSIM (a) `skimage` 2D/kênh | 0.9398 | 0.9430 | (không so trực tiếp) | -0.0032 | |
| PSNR std / min / median / max theo ảnh | 2.58 / 24.76 / 32.89 / 41.48 | 2.54 / 23.25 / 33.23 / 41.25 | | | |
| Input (ảnh mờ) PSNR | 25.640 | 25.640 | | | |

  PSNR gain so với ảnh mờ: +7.28 dB (E03: +7.59). Không ảnh nào kém hơn input, `n_inf_psnr=0`.
- **Đối chiếu với E03 từng ảnh (cùng 1111 ảnh, `scripts/paired_psnr.py`, d = E04 - E03):** trung bình -0.310 dB, std 0.458, 95% CI [-0.337, -0.283], trung vị -0.188;
  E04 tốt hơn ở **67/1111 ảnh (6,0%)**, kém hơn ở 1044 ảnh; paired t-test p = 5e-93, Wilcoxon p = 4e-160, d_z = -0.68. Tức khác biệt là **hệ thống**, không phải
  do vài ảnh ngoại lai. Phân vị của d: 5% = -1.13, 25% = -0.45, 50% = -0.19, 75% = -0.08, 95% = +0.01; cực trị -3.32 (`GOPR0854_11_00-000080`) và +4.35
  (`GOPR0384_11_05-004081`, đây cũng là ảnh có PSNR thấp nhất của E03: 23.25 → 27.60 dB khi full-frame). SSIM basicsr cũng giảm trên 95,3% ảnh.
- **Theo sequence (PSNR trung bình, E03 → E04):** chênh lệch âm ở cả 11 sequence, nhỏ nhất `GOPR0396_11_00` (-0.03) và lớn nhất `GOPR0854_11_00` (-0.69),
  `GOPR0881_11_01` (-0.62), `GOPR0862_11_00` (-0.48); không sequence nào E04 vượt E03 (tỷ lệ ảnh E04 tốt hơn từ 0% đến 21%).
- **Nhất quán với probe 12 ảnh (không log) của E03:** trên đúng 12 ảnh đó (mỗi ảnh thứ 93), E04 cho **32.756** dB, trùng probe fp16 (32.756) tới 3 chữ số thập phân,
  còn E03 là 33.083, tức -0.327 dB; trên toàn bộ 1111 ảnh chênh -0.310 dB. Probe 12 ảnh không bị lệch so với kết quả đầy đủ.
- **Tốc độ / VRAM (RTX 4060 Laptop 8 GB, fp16 full-frame):** 1,41 s/ảnh tính cả đọc/ghi PNG (loop trong script: 1,408 s); forward 1,298 s/ảnh (1 forward/ảnh).
  So với E03 (fp32 tiled 720: 2,99 s/ảnh, forward 2,88 s): **nhanh ~2,1×**. VRAM đỉnh: torch allocated 4,21 GiB (4315 MiB), reserved 5,54 GiB (5678 MiB),
  `nvidia-smi` 5854 MiB (gồm CUDA context) so với 4,49 / 6,05 GiB / 6368 MiB của E03.
- **Diễn giải (thận trọng):**
  - Full-frame fp16 cho **32.918 dB / SSIM(b) 0.9611, trùng paper (32.92 / 0.961) tới ±0.002 dB / 0.0001**, trong khi tiled 720/64 (E03) cao hơn 0,31 dB.
    Kết quả phù hợp với việc paper đánh giá full-frame, và với giả thuyết "tiling làm tăng PSNR trên GoPro test". **Không nên** viết "tái lập chính xác 32.92":
    ta không có MATLAB, không chạy được fp32 full-frame, nên sai khác ở mức 0,00x dB có thể là ngẫu nhiên.
  - E04 **không tự phân tách được cơ chế**: so với E03, nó đổi *đồng thời* tiling và độ chính xác (fp16 vs fp32). Probe 12 ảnh (fp16 ≈ bf16 tới 0,004 dB) gợi ý độ chính xác không quan
    trọng, nhưng bằng chứng trực tiếp đến từ E05 (tile 720 fp16 vs tile 720 fp32 trên cùng tập ảnh).
  - Cơ chế "MDTA gom thống kê toàn cục nên kích thước vùng đầu vào quan trọng" vẫn là **giả thuyết**; còn ít nhất một giải thích cạnh tranh: vùng chồng lấn được trộn từ hai dự đoán
    (một dạng ensemble khi test) và biên của tile thấy ngữ cảnh reflect/zero thay vì ảnh thật. E05 (quét kích thước tile) cho thêm bằng chứng.
  - Về báo cáo: số để so với paper là **E04 (full-frame fp16)**; E03 (tiled 720/64, 33.228 dB) là cấu hình "tốt hơn trên GoPro test" nhưng cần nêu rõ là tiling.
