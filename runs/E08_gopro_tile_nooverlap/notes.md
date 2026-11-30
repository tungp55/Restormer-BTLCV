# E08_gopro_tile_nooverlap

## Mục đích
Trả lời câu hỏi của P2: **tiling giúp Restormer nhờ cửa sổ attention nhỏ hơn, hay nhờ lấy trung bình ở vùng chồng lấn?** (E05: tile 384/64 hơn full-frame +0.68 dB, tile càng nhỏ càng tốt rồi bão hòa.)
Ở đây chạy lại đúng giao thức E05 (checkpoint `motion_deblurring.pth`, **fp32**, cùng 112 ảnh `runs/E05_gopro_tile_sweep/subset_files.txt`, suy luận -> PNG -> `eval_psnr_ssim.py`)
nhưng với **`--tile_overlap 0`** (stride = tile) cho tile 256 / 384 / 512 / 720, rồi so ghép cặp từng ảnh với cấu hình E05 cùng kích thước tile.

## Cài đặt và lưu ý quan trọng về "overlap 0"
- Mã tiling giữ nguyên như E03-E05 (`scripts/test_motion_deblur_tiled.py`, mặc định `--last_window shift`): cửa sổ cuối của mỗi trục **được dịch lùi để chạm biên ảnh**. Vì 1280 và 720 không chia hết cho tile
  (trừ 256 theo chiều rộng), **cửa sổ cuối vẫn chồng lên cửa sổ trước nhiều hơn 0 px** dù overlap danh nghĩa = 0 (xem bảng bố cục trong `docs/10_tile_ablation.md`). Tức E08 *không* loại bỏ hoàn toàn việc lấy trung bình; nó chỉ phân bố
  lại vùng chồng. Số cửa sổ/ảnh ở overlap 0: 256: 15, 384: 8, 512: 6, 720: 2 (E05: 24 [ov 32], 12, 6, 2).
  Hệ quả: **720/0 có đúng cùng cửa sổ với E05 720/64** (kết quả phải trùng từng bit; dùng làm kiểm tra tính xác định), và 512/0 chỉ khác E05 512/64 ở vị trí cửa sổ giữa.
- Để thật sự không có vùng chồng, thêm **E08b_gopro_tile_disjoint** (`--last_window partial`: cắt cửa sổ cuối thay vì dịch lùi).
- Tile 256 trong E05 dùng overlap **32** (không phải 64), nên so với 256/32.
- Trước khi chạy, thêm `--last_window` vào `test_motion_deblur_tiled.py` và kiểm tra trên 3 ảnh (không log, output ở thư mục tạm của scratchpad): chế độ mặc định cho PNG **trùng từng bit** với E05 tile 384/64.
- Chạy: `EXP=E08_gopro_tile_nooverlap scripts/e05_tile_sweep.sh tiled:<tile>:0:fp32 ...` (mỗi cấu hình một attempt qua `run.sh`).

## Nhận xét qua các lần chạy
Cả 4 attempt đều ok, valid=yes, không có lần thất bại. Số liệu đầy đủ, kiểm định ghép cặp: `results/P2_E08_overlap.csv`, `results/P2_paired_tests.csv`, `results/P2_summary.md`, hình `results/P2_E08_overlap.png`
(tổng hợp bằng `scripts/summarize_p2.py`). Phân tích đầy đủ: `docs/10_tile_ablation.md`.

| Attempt | Cấu hình | Cửa sổ/ảnh | Pixel được trung bình | PSNR (dB) | Δ vs full-frame fp16 [CI 95%] | E08 − E05 cùng tile [CI 95%] | Thời gian attempt |
|---|---|---|---|---|---|---|---|
| `2026-11-30_10-40-28` | tile 256 / ov 0 | 15 | 6,7% | 33.273 | +0.445 [+0.251, +0.639] | −0.221 [−0.252, −0.189] (E05: 256/**32**) | 368 s |
| `2026-11-30_10-46-39` | tile 384 / ov 0 | 8 | 25,3% | 33.416 | +0.589 [+0.426, +0.751] | −0.088 [−0.122, −0.054] | 442 s |
| `2026-11-30_10-54-04` | tile 512 / ov 0 | 6 | 53,8% | 33.360 | +0.533 [+0.398, +0.667] | −0.056 [−0.067, −0.045] | 569 s |
| `2026-11-30_11-03-36` | tile 720 / ov 0 | 2 | 12,5% | 33.115 | +0.287 [+0.179, +0.395] | **0.000000** (cùng cửa sổ với E05 720/64) | 424 s |

- **Overlap danh nghĩa 0 không có nghĩa là không chồng lấn** vì cửa sổ cuối dịch lùi: ở tile 384, 25% pixel vẫn được hai cửa sổ phủ (x = 0, 384, 768, 896; y = 0, 336); ở tile 512, 54% (x = 0, 512, 768; y = 0, 208), **đúng bằng** E05 512/64 (cùng số cửa sổ, cùng phần chồng, chỉ khác vị trí cửa sổ giữa).
  Tile 720/0 và 720/64 cho **đúng các cửa sổ** (y = 0; x = 0, 560) nên PSNR trùng từng ảnh (sai khác lớn nhất 0.000000 dB): kiểm tra tính xác định của pipeline.
- Giảm overlap (E08 vs E05) làm PSNR giảm ở cả ba tile có thể so sánh, nhỏ nhưng nhất quán theo ảnh (tốt hơn chỉ ở 7-9/112 ảnh): −0.22 / −0.09 / −0.06 dB cho 256 / 384 / 512, p ≤ 1e-6. Tuy vậy mọi cấu hình E08 vẫn hơn full-frame rõ rệt
  (+0.29 đến +0.59 dB, CI không chứa 0), tức phần lớn gain còn lại khi gần như không có trung bình. Phân tách sạch hơn nằm ở E08b (cửa sổ rời nhau hoàn toàn).
- Thời gian giảm theo số cửa sổ: 2,48 / 3,14 / 4,28 / 2,99 s/ảnh (E05: 3,98 / 4,75 / 4,33 / 3,00). VRAM đỉnh như E05 (cùng kích thước cửa sổ lớn nhất).
- Ảnh output: `Restormer/Motion_Deblurring/results/E08_gopro_tile_nooverlap/<attempt>/GoPro/`.
