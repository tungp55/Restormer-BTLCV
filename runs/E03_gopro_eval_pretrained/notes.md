# E03_gopro_eval_pretrained

## Mục đích
Đánh giá checkpoint pretrained chính thức `Motion_Deblurring/pretrained_models/motion_deblurring.pth` (Restormer đầy đủ,
26,13M tham số) trên **toàn bộ GoPro test (1111 ảnh 1280×720)** và so với paper: **PSNR 32.92 dB / SSIM 0.961**.
Kèm baseline "identity" (ảnh mờ so với GT). Hướng dẫn chạy và bảng kết quả: `docs/07_eval_gopro_pretrained.md`.

## Cài đặt
- Suy luận: ban đầu dùng `Motion_Deblurring/test.py` **nguyên bản** (fp32, full-frame); vì OOM nên attempt hợp lệ dùng
  `scripts/test_motion_deblur_tiled.py` (cùng pipeline: /255, reflect-pad bội số 8, clamp, `img_as_ubyte`), **tile 720, overlap 64**
  (stride 656 → 2 tile mỗi ảnh ở x = 0 và 560, vùng chồng thực tế 160 px), trộn bằng trọng số tuyến tính chuẩn hoá theo pixel.
- Đo lường: `scripts/eval_psnr_ssim.py`. PSNR kiểu MATLAB (uint8 RGB, MSE toàn bộ phần tử, peak 255); SSIM hai cách:
  (a) `skimage` (2D từng kênh, Gaussian 11×11 σ=1.5, `use_sample_covariance=False`) và
  (b) `basicsr.metrics.calculate_ssim` (crop_border=0). **Lưu ý:** bản `basicsr` trong repo Restormer đã bị tác giả sửa
  thành SSIM **3D** (Gaussian 11×11×11 trên khối H×W×3, replicate padding, chạy bằng `.cuda()`), mục đích khớp `ssim` MATLAB
  trên ảnh RGB. Vì vậy (b) mới là cái gần với `evaluate_gopro_hide.m` hơn (chưa kiểm chứng được vì máy không có MATLAB).
- Ảnh output: `Restormer/Motion_Deblurring/results/E03_gopro_eval_pretrained/<attempt>/GoPro/` (1,4 GB, mỗi attempt một thư mục).

## Nhận xét qua các lần chạy
- **2026-11-29_17-40-55 (failed, valid=no):** `test.py` nguyên bản, full-frame fp32. OOM ngay ở ảnh đầu tiên (0/1111):
  `Tried to allocate 898 MiB`, đã cấp 6,35 GiB / dung lượng 7,62 GiB, tại `F.gelu(x1) * x2` trong FeedForward. Giữ lại làm bằng chứng.
- **2026-11-29_17-43-43 (ok, valid=yes):** tiled 720/64, 1111 ảnh, tổng 4182 s (suy luận 3325 s + đánh giá ~14 phút).

| | Ours (tiled 720/64) | Paper | Δ |
|---|---|---|---|
| PSNR (dB) | **33.228** | 32.92 | +0.31 |
| SSIM (b) basicsr 3D | **0.9633** | 0.961 | +0.002 |
| SSIM (a) skimage 2D/kênh | 0.9430 | 0.961 | -0.018 (khác định nghĩa, không so trực tiếp) |
| Input (identity) PSNR / SSIM(a) / SSIM(b) | 25.640 / 0.7903 / 0.8597 | | |

  Cải thiện so với ảnh mờ: +7.59 dB PSNR (trung vị +7.80), không ảnh nào kém hơn input (gain nhỏ nhất +0.46 dB, lớn nhất +13.60 dB).
  PSNR theo ảnh: trung bình 33.23, std 2.54, min 23.25, max 41.25; 111/1111 ảnh dưới 30 dB.
- Tốc độ / VRAM (RTX 4060 Laptop 8 GB, fp32): 2,99 s/ảnh tính cả đọc/ghi PNG (2,88 s/ảnh chỉ forward = 2 tile × 1,44 s);
  VRAM đỉnh: torch allocated 4,49 GiB, reserved 6,05 GiB, nvidia-smi 6368 MiB (gồm CUDA context).
- **Diễn giải (quan trọng):** PSNR cao hơn paper 0,31 dB **không** nên đọc là "vượt paper". Vì tiling làm đổi thống kê toàn cục của
  attention theo kênh và model được train trên patch 128-384 (không phải 1280×720), tile nhỏ có thể cho kết quả tốt hơn full-frame.
  Probe **không được log** (12 ảnh, mỗi ảnh thứ 93; `scripts/probe_fullframe_amp_vs_tiled.py`): tiled-720 fp32 = 33.083 dB,
  full-frame fp16 autocast = 32.756 dB, full-frame bf16 = 32.752 dB. Tức full-frame thấp hơn tiled ~0,33 dB, đúng bằng khoảng chênh với paper
  (fp16 và bf16 giống nhau tới 0,004 dB nên không phải do độ chính xác). Một probe khác trên 3 ảnh: tile 512/overlap 48 cho 31.92 dB so với
  31.55 dB của tile 720 → tile càng nhỏ càng tốt trên mẫu nhỏ đó. Đề xuất nếu cần xác nhận chắc chắn: experiment mới chạy full-frame
  fp16 trên cả 1111 ảnh (vừa 8 GB, ~4,3 GiB) và/hoặc quét kích thước tile.
- **Sai khác so với paper/`evaluate_gopro_hide.m`:** (1) tiling thay vì full-frame fp32; (2) không có MATLAB nên không kiểm chứng
  được SSIM MATLAB; hai SSIM Python cho giá trị khác nhau rõ rệt (0,943 vs 0,963) do 2D/3D, nên **khi báo cáo phải nói rõ dùng cái nào**
  (khuyến nghị dùng `ssim_basicsr` để so với paper và `ssim_skimage` chỉ để tham khảo); (3) paper lấy trung bình theo ảnh, ở đây cũng vậy
  (không có ảnh nào MSE=0, `n_inf_psnr=0`).
- **Ảnh khó (để phân tích lỗi sau này):** gain thấp nhất: `GOPR0384_11_00-000087` (+0.46), `GOPR0396_11_00-000097` (+0.59),
  `GOPR0384_11_00-000064` (+0.99), `GOPR0396_11_00-000085` (+1.17), `GOPR0410_11_00-000167` (+1.50). PSNR tuyệt đối thấp nhất:
  `GOPR0384_11_05-004081` (23.25), `GOPR0854_11_00-000027` (25.47). Gain cao nhất toàn ở `GOPR0881_11_01`
  (`-000204` +13.60, `-000229`, `-000236`, `-000285`, `-000241`). Tương quan giữa PSNR input và gain = -0.65: ảnh ít mờ thì gain nhỏ.
  Xem bản đồ lỗi của `-000087` và `0410_..._000167`: lỗi còn lại tập trung ở các cạnh sắc trên toàn ảnh dù vùng mờ chuyển động đã
  được khử (giả thuyết: sai lệch căn chỉnh dưới pixel giữa GT và khung trung tâm của chuỗi mờ, không phải mô hình thất bại; chưa kiểm chứng).
