# E08b_gopro_tile_disjoint

## Mục đích
Phần bổ sung của E08 (không có trong kế hoạch ban đầu): ở E08, "overlap 0" với cửa sổ cuối dịch lùi vẫn để lại vùng chồng lấn (xem `runs/E08_gopro_tile_nooverlap/notes.md`),
nên chưa tách được "cửa sổ nhỏ" khỏi "trung bình vùng chồng". E08b dùng **`--last_window partial`**: cửa sổ cuối được cắt tại biên ảnh (nhỏ hơn tile), `--tile_overlap 0`, nên các cửa sổ **rời nhau hoàn toàn**
(độ phủ trung bình đúng 1,0×, không pixel nào được trung bình). Mọi thứ khác như E05/E08 (fp32, 112 ảnh, PNG -> `eval_psnr_ssim.py`).
Đổi phương pháp chia cửa sổ -> experiment mới (quy ước `00_logging.md`), không phải attempt mới của E08.

## Cài đặt
- Cửa sổ: tile 256: y = 0, 256, 512 (kích thước 256, 256, 208), x = 0, 256, ..., 1024; tile 384: y = 0, 384 (384, 336), x = 0, 384, 768, 1152 (384, 384, 384, **128**); tile 512: y = 0, 512 (512, 208), x = 0, 512, 1024 (512, 512, 256);
  tile 720: y = 0 (720), x = 0, 720 (720, 560). Mọi kích thước là bội của 8. Cửa sổ cuối nhỏ (ví dụ rộng 128 ở tile 384) có ngữ cảnh khác các cửa sổ còn lại; đây là một yếu tố nhiễu của thiết kế này.
- Chạy: `EXP=E08b_gopro_tile_disjoint scripts/e05_tile_sweep.sh tiled:<tile>:0:fp32:partial ...`.

## Nhận xét qua các lần chạy
Cả 4 attempt đều ok, valid=yes, không có lần thất bại. Dùng `--last_window partial --tile_overlap 0` => độ phủ trung bình đúng 1,00x, 0% pixel được trung bình (số cửa sổ/ảnh: 15 / 8 / 6 / 2, như E08).

| Attempt | Cấu hình | PSNR (dB) | Δ vs full-frame fp16 [CI 95%] (hiệu ứng cửa sổ nhỏ) | E05 − E08b [CI 95%] (hiệu ứng trung bình/vá đường nối) | Thời gian attempt |
|---|---|---|---|---|---|
| `2026-11-30_11-10-45` | tile 256 | 33.163 | +0.336 [+0.147, +0.524] | +0.330 [+0.285, +0.374] | 349 s |
| `2026-11-30_11-16-38` | tile 384 | 33.293 | +0.465 [+0.299, +0.632] | +0.211 [+0.159, +0.263] | 365 s |
| `2026-11-30_11-22-47` | tile 512 | 33.226 | +0.398 [+0.229, +0.566] | +0.191 [+0.112, +0.269] | 370 s |
| `2026-11-30_11-29-00` | tile 720 | 33.042 | +0.214 [+0.101, +0.328] | +0.073 [+0.052, +0.093] | 386 s |

- **Tile rời nhau vẫn hơn full-frame ở mọi kích thước** (CI không chứa 0, tốt hơn ở 76-94/112 ảnh): cửa sổ nhỏ tự nó đã cho +0.21 đến +0.47 dB, tức **50-75% tổng gain của E05** (256: 50%, 384: 69%, 512: 68%, 720: 75%).
  Phần còn lại (+0.07 đến +0.33 dB, p ≤ 1e-5) đến từ vùng chồng lấn + trung bình.
- **Phần "trung bình" thực ra chủ yếu là vá đường nối.** Phân tích theo khoảng cách tới đường nối của lưới rời (`results/P2_E08b_seam_profile.csv`, PSNR gộp theo band): ở tile 384, pixel cách đường nối ≥ 64 px (58% diện tích)
  rời nhau cho **+0.66 dB** so với full-frame, còn overlap 64 cho +0.56 dB trên cùng các pixel (không hơn); sát đường nối (0-8 px, 6% diện tích) tile rời **mất −1.36 dB** so với full-frame và overlap đưa về +0.66 dB.
  Tức overlap không tạo thêm lợi ích "ensemble" ở phần trong tile; nó chỉ loại bỏ thiệt hại ở biên cửa sổ (reflect-padding ở biên làm mất ngữ cảnh).
- **Nhiễu của thiết kế:** ở tile 384 cửa sổ cuối rộng chỉ 128 px (x = 1152-1280), ở 512 là 256 px; kết quả "rời nhau" vì thế hơi bi quan so với một lưới chia đều. Ngoài ra band ≥ 64 px lấy theo đường nối của lưới rời, và overlap thay đổi vị trí cửa sổ nên so sánh theo band chỉ mang tính chẩn đoán.
- Thời gian 2,3-2,6 s/ảnh (ít pixel xử lý nhất). Ảnh output: `Restormer/Motion_Deblurring/results/E08b_gopro_tile_disjoint/<attempt>/GoPro/`.
