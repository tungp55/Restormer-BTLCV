# Nhật ký thực hiện — BTL Restormer (Image Deblurring)

Các bước đã chạy, theo thứ tự. Mỗi file ghi lệnh chạy được ngay (copy–paste) và kết quả thu được.

| File | Nội dung |
|---|---|
| [PLAN.md](PLAN.md) | **Kế hoạch tổng + trạng thái từng experiment** |
| [00_logging.md](00_logging.md) | **Quy ước lưu log, experiment, attempt** (đọc trước) |
| [01_setup_env.md](01_setup_env.md) | Clone repo, tạo env conda (PyTorch 2.5 + CUDA 12.4), sửa tương thích |
| [02_download_data.md](02_download_data.md) | Tải GoPro (Hugging Face) và link checkpoint pretrained |
| [03_prepare_gopro.md](03_prepare_gopro.md) | Sắp xếp dataset, cắt patch, tạo subset |
| [04_benchmark.md](04_benchmark.md) | Đo tốc độ / VRAM của model full và model nhỏ |
| [05_train_smoke.md](05_train_smoke.md) | Chạy thử training trên subset 2000 patch |
| [06_checkpoints.md](06_checkpoints.md) | Tải 12 checkpoint pretrained từ mirror Hugging Face, kiểm tra load `strict=True` |
| [07_eval_gopro_pretrained.md](07_eval_gopro_pretrained.md) | E03: đánh giá checkpoint pretrained trên GoPro test (PSNR/SSIM, tiling vì OOM 8 GB), script đo metric |
| [08_eval_fullframe_and_tile_sweep.md](08_eval_fullframe_and_tile_sweep.md) | E04: full-frame fp16 trên 1111 ảnh (32.918 dB, khớp paper); E05: quét tile 256-720 + fp16 trên tập con 112 ảnh, kiểm định ghép cặp |
| [09_baselines_gopro.md](09_baselines_gopro.md) | P1 (E06, E07): MPRNet 32.658 dB, NAFNet-w64 33.710 dB (full-frame fp16, 1111 ảnh, cùng giao thức E04), params/GFLOPs, đóng góp của TLC, kiểm định ghép cặp; checkpoint baseline |
| [10_tile_ablation.md](10_tile_ablation.md) | P2 (E08, E08b, E09, E10): tile không chồng lấn (cửa sổ nhỏ chiếm 50-75% gain; phần "trung bình" thực ra là vá đường nối), tile 384/64 trên 1111 ảnh (33.641 dB, +0.72 dB so với full-frame, +0.73 dB trên 999 ảnh độc lập), tiling cho NAFNet/MPRNet (+0.52/+0.54 dB ở tile 384: gain cùng cỡ Restormer, bác bỏ giả thuyết "CNN không bị"); `results/P2_*` |

## Cấu trúc thư mục BTL

```
BTL/
├── instruction.txt          # đề bài
├── docs/                    # (thư mục này) hướng dẫn từng bước
├── scripts/                 # script tự viết (organize, subset, benchmark, eval, baseline)
├── configs/                 # YAML config tự tạo
├── runs/                    # mỗi experiment một thư mục, mỗi lần chạy một attempt (xem 00)
├── results/experiments.csv  # bảng tổng mọi attempt
├── patches/                 # thay đổi so với Restormer upstream
├── logs/                    # log thô cài đặt / tải dữ liệu (không vào git)
├── Restormer/               # repo gốc swz30/Restormer (đã sửa nhỏ, xem 01)
├── image-deblurring/        # repo tham khảo hamzafer/image-deblurring (chỉ đọc)
└── baselines/               # MPRNet, NAFNet (không sửa; chỉ README.md vào git, xem 09)
```

## Việc còn lại

- [x] Tải checkpoint `motion_deblurring.pth` bằng trình duyệt (xem 02, 06).
- [x] Đánh giá pretrained trên GoPro test (PSNR/SSIM) + baseline (xem 07; tiled 720/64: 33.23 dB, SSIM 0.963).
- [x] Full-frame fp16 (E04: 32.918 dB, SSIM 0.9611, khớp paper) và quét kích thước tile (E05: tile ≤ 512 hơn full-frame ~+0.6 dB), xem 08.
- [x] Baseline P1 (xem 09): MPRNet 32.658 dB, NAFNet-w64 + TLC 33.710 dB, Restormer 32.918 dB (cùng giao thức full-frame fp16, 1111 ảnh); cả ba khớp số công bố ≤ 0.02 dB.
- [x] P2 (xem 10): tile không chồng lấn, tile 384/64 trên 1111 ảnh (33.641 dB), tiling cho baseline; gain của tiling chủ yếu do cửa sổ nhỏ hơn và không riêng Restormer.
- [ ] Thí nghiệm ablation với model nhỏ.
