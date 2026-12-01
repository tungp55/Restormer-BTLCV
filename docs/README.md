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
| [11_training_ablation.md](11_training_ablation.md) | P3 (E11-E14): train Restormer nhỏ (3,8 M, 20k iter, GoPro đủ 16 824 patch) và ablation một yếu tố: E11 baseline 2 seed (27.322 / 27.474 dB; **seed spread 0.15 dB** = noise floor), E12 L1 + FFT loss (+0.00, không phân biệt được), E13 GDFN → FFN thường (**−0.33 dB**, −18% params, trên noise), E14 MDTA không dwconv (−0.09, không phân biệt được); code `ext/`, `scripts/train_ext.py`; đánh giá bổ sung tile 384 (E11c); `results/P3_*` |
| [12_analysis.md](12_analysis.md) | P4 (phân tích, không chạy model mới): 5 hình định tính (gain lớn nhất / điển hình / khó nhất / tile thua nhiều nhất / tile hơn nhiều nhất; crop + bản đồ sai số cùng thang), phân tích 57 ảnh mà tile 384 thua full-frame (ảnh gần sắc; thua lớn là sai số trong một cửa sổ, không ở đường nối), phổ tần số output vs GT (tile giảm sai số mọi dải; loss FFT không phân biệt được với noise seed), bảng + hình accuracy–complexity, tổng hợp giải thích hiện tượng tile (đã đo vs giả thuyết); `scripts/p4_*.py`, `results/figures/P4_*.png`, `results/P4_*` |
| [13_denoising.md](13_denoising.md) | P5: Gaussian color denoising σ 15/25/50 trên CBSD68, Kodak24, McMaster, Urban100 (nguồn dữ liệu + SHA-256); Restormer blind/non-blind khớp paper ±0.005 dB, script gốc cho ảnh giống hệt; baseline DRUNet (DPIR) khớp ≤ 0.017 dB, kém Restormer 0.08–0.40 dB nhưng nhanh hơn 4–6×; bẫy dữ liệu Kodak crop; `scripts/p5_*`, `results/P5_*` |
| [../README.md](../README.md) | **P6:** README gốc: kết quả chính, cài đặt (env, patch, dữ liệu, checkpoint, baseline theo commit), bảng ID → lệnh → tài liệu → kết quả cho E01-E14, quy ước log, phần cứng/thời gian |
| [../report/report.md](../report/report.md) | **P6:** báo cáo đầy đủ (tiếng Việt) + `report.pdf` (`scripts/md_to_pdf.py`); [../report/slides.md](../report/slides.md) (Marp, 20 slide); [../report/qa_prep.md](../report/qa_prep.md) (23 câu hỏi dự kiến) |

## Cấu trúc thư mục BTL

```
BTL/
├── README.md                # trang chủ GitHub: tóm tắt, cài đặt, một lệnh cho mỗi experiment E01-E14 (P6)
├── instruction.txt          # đề bài + tiêu chí chấm
├── report/                  # P6: report.md (+ report.pdf), slides.md (Marp), qa_prep.md (hỏi đáp)
├── docs/                    # (thư mục này) hướng dẫn từng bước
├── ext/                     # P3: loss/khối mở rộng cắm vào basicsr (không sửa Restormer/): losses.py, blocks.py, archs.py (xem 11)
├── scripts/                 # script tự viết (organize, subset, benchmark, eval, baseline, train_ext, p3_*, p4_*, md_to_pdf)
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
- [x] P3 (xem 11): ablation train với Restormer nhỏ: noise floor giữa hai seed 0.15 dB; chỉ GDFN → FFN thường (−0.33 dB) vượt noise; loss FFT và bỏ dwconv của MDTA không phân biệt được.
- [x] P4 (xem 12): hình định tính, phân tích lỗi tile, phổ tần số, accuracy–complexity, giải thích hiện tượng tile (cơ chế còn là giả thuyết).
- [x] P6 (xem `../README.md`, `../report/`): README gốc, báo cáo, slide Marp, hỏi đáp.
- [x] P5 (xem 13): Gaussian color denoising; Restormer khớp paper ±0.005 dB, hơn DRUNet +0.08…+0.40 dB, chậm 4–6×.
- [ ] Chưa làm (tuỳ chọn): render slide Marp (`marp`/`npx @marp-team/marp-cli` không có sẵn offline).
