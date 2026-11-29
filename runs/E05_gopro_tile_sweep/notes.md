# E05_gopro_tile_sweep

## Mục đích
Làm rõ **vì sao tiled 720/64 (E03: 33.228 dB) cao hơn full-frame fp16 (E04: 32.918 dB)**: quét kích thước tile (256, 384, 512, 720, và full-frame) với checkpoint pretrained
`motion_deblurring.pth`, thêm đối chứng **tile 720 fp16** để tách riêng ảnh hưởng của độ chính xác (fp16 vs fp32) khỏi ảnh hưởng của tiling.
Giả thuyết cần kiểm tra: attention theo kênh (MDTA) của Restormer gom thống kê trên toàn bộ vùng đầu vào, model train trên patch 128-384 nên cửa sổ test nhỏ hơn làm giảm
lệch phân phối train/test (ý tưởng của TLC, Chu et al., ECCV 2022). Hướng dẫn chạy và bảng đầy đủ: `docs/08_eval_fullframe_and_tile_sweep.md`.

## Cài đặt
- **Tập con:** mỗi ảnh thứ 10 của danh sách test đã sort tự nhiên (chỉ số 0, 10, 20, …, 1110) = **112 ảnh** (không phải 111: `range(0, 1111, 10)` có 112 phần tử). Danh sách ở
  `runs/E05_gopro_tile_sweep/subset_files.txt`, dùng **y hệt** cho cả 6 attempt (cả suy luận lẫn đánh giá, qua `--file_list`). Phân bố theo sequence: 8-14 ảnh mỗi sequence.
  Tạo bằng: `ls Datasets/test/GoPro/input | sort -V | sed 's/\.png$//' | awk 'NR%10==1'`.
- **6 attempt** (chạy tuần tự bằng `scripts/e05_tile_sweep.sh`, mỗi attempt qua `scripts/run.sh`, ghi chú `-n` mô tả cấu hình):

| Attempt | Cấu hình | Số cửa sổ / ảnh | Thời gian attempt |
|---|---|---|---|
| `2026-11-29_22-50-50` | tile 256, overlap 32, fp32 | 24 (6×4) | 543 s |
| `2026-11-29_22-59-56` | tile 384, overlap 64, fp32 | 12 (4×3) | 630 s |
| `2026-11-29_23-10-29` | tile 512, overlap 64, fp32 | 6 (3×2) | 577 s |
| `2026-11-29_23-20-09` | tile 720, overlap 64, fp32 | 2 (2×1) | 427 s |
| `2026-11-29_23-27-20` | tile 720, overlap 64, fp16 autocast | 2 | 264 s |
| `2026-11-29_23-31-47` | full-frame, fp16 autocast | 1 | 248 s |

- Suy luận: `scripts/test_motion_deblur_tiled.py` (`--tile --tile_overlap --precision --full_frame --file_list --timing_json`), cùng pipeline với E03/E04. **Lưu ý về bố cục cửa sổ:** cửa sổ cuối được
  dịch lùi để chạm biên ảnh nên vùng chồng thực tế khác "overlap" danh nghĩa. Ví dụ tile 384/64 theo chiều cao 720 cho các cửa sổ bắt đầu ở y = 0, 320, 336 (hai cửa sổ cuối gần như trùng nhau, chồng 368 px),
  theo chiều rộng x = 0, 320, 640, 896; tile 512/64: y = 0, 208 và x = 0, 448, 768; tile 720/64: y = 0 và x = 0, 560; tile 256/32: y = 0, 224, 448, 464 và x = 0, 224, …, 896, 1024.
  Số pixel xử lý mỗi ảnh vì thế khác nhau (256: 1,57 M; 384: 1,77 M; 512: 1,57 M; 720: 1,04 M; full: 0,92 M) và ảnh hưởng đến thời gian.
- **Ảnh output vẫn được lưu PNG** (không dùng phương án bỏ PNG): `Restormer/Motion_Deblurring/results/E05_gopro_tile_sweep/<attempt>/GoPro/` (112 ảnh mỗi attempt, ~0,15 GB), nên metric được tính từ chính các file PNG
  (`eval_psnr_ssim.py --file_list`), đúng như pipeline E03/E04. Không có phép tính metric trong bộ nhớ nào.
- Mỗi `metrics.json` có: `tile, overlap, precision, psnr, ssim_basicsr, ssim_skimage, input_psnr, s_per_image, peak_vram_torch_allocated_mib, peak_vram_torch_reserved_mib, peak_vram_nvidia_smi_mib` (+ `forward_s_per_image`, `windows_per_image`, ...).
  Full-frame ghi `tile = 0, overlap = 0, mode = fullframe`.
- `s_per_image` = trung bình thời gian vòng lặp ảnh trong script (đọc + pad + forward các cửa sổ + trộn + ghi PNG), **không** tính nạp model; `forward_s_per_image` chỉ tính forward.
  (E03/E04 báo cáo `inference_wall_s_per_image` gồm cả khởi động process; khác `s_per_image` dưới 0,03 s/ảnh trên 1111 ảnh.) GPU là laptop dùng chung nên thời gian chỉ mang tính tham khảo, chạy tuần tự từng attempt.
- Tổng hợp: `scripts/summarize_e05.py` → `results/E05_tile_sweep.csv`, `results/E05_tile_sweep.png`, `results/E05_paired_tests.csv`. Kiểm định ghép cặp dùng `scripts/paired_psnr.py`.

## Nhận xét qua các lần chạy
Cả 6 attempt đều ok, valid=yes, không có lần thất bại.

**Kết quả (112 ảnh, mean PSNR theo ảnh; SSIM(b) = `basicsr` 3D):**

| Cấu hình | PSNR (dB) | Δ vs full-frame fp16 | SSIM (b) | SSIM (a) | s/ảnh | forward s/ảnh | VRAM torch alloc / reserved (GiB) | VRAM nvidia-smi (MiB) |
|---|---|---|---|---|---|---|---|---|
| tile 256 / ov 32, fp32 | 33.493 | +0.665 | 0.9641 | 0.9446 | 3.98 | 3.87 | 0.67 / 0.88 | 1084 |
| tile 384 / ov 64, fp32 | **33.504** | +0.676 | **0.9642** | 0.9448 | 4.75 | 4.64 | 1.36 / 1.84 | 2070 |
| tile 512 / ov 64, fp32 | 33.416 | +0.588 | 0.9641 | 0.9443 | 4.33 | 4.22 | 2.33 / 3.12 | 3367 |
| tile 720 / ov 64, fp32 | 33.115 | +0.287 | 0.9618 | 0.9411 | 3.00 | 2.90 | 4.48 / 6.05 | 6368 |
| tile 720 / ov 64, fp16 | 33.115 | +0.287 | 0.9618 | 0.9411 | 1.55 | 1.44 | 2.45 / 3.21 | 3461 |
| full-frame, fp16 | 32.828 | 0 | 0.9602 | 0.9385 | 1.40 | 1.30 | 4.21 / 5.54 | 5853 |
| (input mờ) | 25.488 | | 0.8583 | 0.7886 | | | | |

  (Lưu ý: PSNR của tập con 112 ảnh thấp hơn toàn bộ 1111 ảnh khoảng 0,1 dB cho cả tile 720 và full-frame (33.115 vs 33.228 và 32.828 vs 32.918), nên **không so trực tiếp các số này với paper 32.92**;
  chỉ so các cấu hình với nhau trên cùng tập con.)

**Kiểm tra nhất quán:** PSNR từng ảnh của E05 tile 720/64 fp32 trùng E03 trên 112 ảnh đó và của E05 full-frame fp16 trùng E04 (sai khác lớn nhất 0.000000 dB), tức pipeline mới tái lập đúng E03/E04.

**Kiểm định ghép cặp (PSNR từng ảnh, d = A - B, n = 112, `results/E05_paired_tests.csv`):**

| A vs B | mean d (dB) | std d | 95% CI | trung vị | A tốt hơn | t-test p | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| **tile 384/64 fp32 (tốt nhất) vs full-frame fp16** | **+0.676** | 0.885 | [+0.511, +0.842] | +0.425 | **107/112 (95,5%)** | 8.4e-13 | 1.9e-17 |
| tile 256/32 fp32 vs full-frame fp16 | +0.665 | 1.087 | [+0.462, +0.869] | +0.416 | 101/112 (90,2%) | 2.6e-9 | 3.5e-14 |
| tile 512/64 fp32 vs full-frame fp16 | +0.588 | 0.743 | [+0.449, +0.728] | +0.372 | 109/112 (97,3%) | 1.8e-13 | 1.6e-18 |
| tile 720/64 fp32 vs full-frame fp16 | +0.287 | 0.577 | [+0.179, +0.395] | +0.168 | 103/112 (92,0%) | 6.9e-7 | 2.4e-17 |
| tile 720/64 fp16 vs full-frame fp16 (cùng độ chính xác) | +0.287 | 0.575 | [+0.179, +0.395] | +0.168 | 103/112 (92,0%) | 6.5e-7 | 2.5e-17 |
| tile 720 fp32 vs tile 720 fp16 (cùng tiling) | -0.0000 | 0.0025 | [-0.0005, +0.0005] | +0.0002 | 68/112 | 0.98 | 0.052 |
| tile 256 vs tile 384 (fp32) | -0.011 | 0.412 | [-0.088, +0.066] | -0.014 | 48/112 | 0.78 | 0.23 |
| tile 384 vs tile 512 (fp32) | +0.088 | 0.365 | [+0.019, +0.156] | +0.054 | 91/112 | 0.012 | 8.1e-10 |
| tile 512 vs tile 720 (fp32) | +0.301 | 0.300 | [+0.245, +0.358] | +0.207 | 109/112 (97,3%) | 1.2e-18 | 7.6e-20 |

  (CI 95% theo phân phối t trên d; p-value là hai phía, **chưa hiệu chỉnh** cho việc so nhiều cặp. Tile 384 được chọn là "tốt nhất" sau khi nhìn kết quả trên chính tập này, nhưng 256/384/512 đều
  cho lợi thế lớn nên việc chọn không ảnh hưởng kết luận.)

**Diễn giải (thận trọng):**
- **Lợi thế của tiling so với full-frame là hệ thống, không phải do vài ảnh:** tile ≤ 512 hơn full-frame fp16 trung bình +0.59 đến +0.68 dB, trên 90-97% số ảnh; tile 384 hơn ở 107/112 ảnh (kém hơn ở 5 ảnh).
  Với tile 720 (cấu hình E03) lợi thế là +0.29 dB trên 92% ảnh, khớp với chênh 0,31 dB trên 1111 ảnh của E03 vs E04.
- **Tile càng nhỏ PSNR càng cao rồi bão hòa:** full-frame 32.83 → 720: 33.11 → 512: 33.42 → 384: 33.50 ≈ 256: 33.49. Từ 720 xuống 512 tăng +0.30 dB (97% ảnh), 512 xuống 384 thêm +0.09 dB,
  còn 384 vs 256 **không phân biệt được** (-0.011 dB, CI chứa 0, p = 0.78). Xu hướng này **phù hợp** với giả thuyết train/test mismatch (đỉnh nằm ở cỡ 256-384, cùng cỡ patch lúc train), nhưng
  **chưa chứng minh cơ chế**.
- **Độ chính xác không phải nguyên nhân:** tile 720 fp16 và fp32 cho cùng PSNR (chênh trung bình -0.0000 dB, std 0.0025 dB, 95% CI ±0.0005 dB) trong khi fp16 nhanh gấp ~1,9 lần
  (1,55 vs 3,00 s/ảnh) và dùng ít VRAM hơn (2,45 vs 4,48 GiB). Ghép với E04, khác biệt full-frame fp16 vs tiled 720 fp32 (-0.31 dB) là do tiling. (Đó là bằng chứng ở tile 720; full-frame fp32
  không chạy được nên không kiểm trực tiếp, nhưng fp16 ≈ bf16 tới 0,004 dB ở full-frame trong probe 12 ảnh của E03.)
- **Yếu tố gây nhiễu chưa tách được:** kích thước tile và mức dư thừa/trộn thay đổi cùng nhau. Phủ trung bình mỗi pixel: full 1,0×, tile 720 1,12×, tile 512 và 256 khoảng 1,7×, tile 384 khoảng 1,9×
  (trộn các dự đoán ở vùng chồng giống một dạng ensemble khi test), và biên cửa sổ thấy ngữ cảnh reflect/zero. Số liệu ở đây không tách được ảnh hưởng "cửa sổ nhỏ" khỏi "trung bình nhiều dự đoán". Một thí nghiệm
  đối chứng (E06 đề xuất): tile 256/384/512 với overlap 0 (không ensemble, chỉ dịch cửa sổ cuối) hoặc kiểm tra thêm với TLC thực sự (thống kê toàn cục tính trên toàn ảnh, áp dụng cho cửa sổ).
- **Tốc độ / VRAM:** thời gian tỉ lệ gần với số pixel được xử lý (kể cả vùng chồng): fp32 tile 720 (1,04 M px) 3,00 s, tile 512 (1,57 M px) 4,33 s, tile 384 (1,77 M px) 4,75 s, tile 256 (1,57 M px) 3,98 s (cửa sổ nhỏ chạy hiệu quả
  hơn). Tile 384/64 là cấu hình PSNR cao nhất nhưng chậm nhất. VRAM đỉnh giảm mạnh theo tile (256: 0,67 GiB; 512: 2,33 GiB; 720: 4,48 GiB fp32). **Cân bằng:** tile 512/64 fp32 mất 0,09 dB so với 384 nhưng nhanh hơn 9% và
  nhẹ hơn; trong các cấu hình fp16 (nhanh gần bằng full-frame), mới chỉ đo tile 720 fp16. Chưa đo tile ≤ 512 ở fp16, nhưng vì fp16 không đổi PSNR, chạy tile 384/512 ở fp16 có thể nhanh ~2× với cùng PSNR (suy luận, chưa chạy).
- **Về báo cáo:** nếu so với paper (32.92), dùng full-frame (E04: 32.918 dB, 0.9611). Nếu báo kết quả tốt nhất của mình, ghi rõ "tiled, tile 384, overlap 64" (+0.68 dB trên tập con 112 ảnh,
  chưa chạy tile 384 trên cả 1111 ảnh).
