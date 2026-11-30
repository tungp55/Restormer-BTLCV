# Kế hoạch thực hiện BTL

Cập nhật: 2026-11-30. Trạng thái: ✅ xong · 🔄 đang chạy · ⏳ chưa làm · ⛔ bỏ

## Nguyên tắc

1. **Không sửa code trong `Restormer/`** (trừ fix tương thích đã có trong `patches/`). Mọi thứ mới
   (loss, kiến trúc, script đánh giá) nằm trong `BTL/scripts/` và `BTL/ext/`, được "cắm" vào basicsr
   qua script wrapper (`scripts/train_ext.py`) thay vì sửa file của repo. Như vậy đọc repo gốc vẫn
   đúng như paper, và đọc phần của mình chỉ cần đọc `ext/`.
2. **Mọi lần chạy đều qua `scripts/run.sh`** → có `runs/<EXP_ID>/<attempt>/` + dòng trong
   `results/experiments.csv` (xem `00_logging.md`).
3. Mỗi experiment có `notes.md` (mục đích, kết quả, nhận xét); mỗi giai đoạn có một file `docs/NN_*.md`.
4. Cùng một giao thức đánh giá khi so sánh model (cùng tập ảnh, cùng cách chạy full-frame/tile, cùng metric).
5. GPU chỉ có một → các experiment chạy **tuần tự**.

## Giai đoạn

### P0. Hạ tầng + tái lập kết quả paper ✅ (Mục 2)

| ID | Nội dung | Kết quả |
|---|---|---|
| E01 | Benchmark tốc độ/VRAM | Full model chỉ vừa batch 2×128 |
| E02 | Train thử trên subset | Pipeline chạy OK |
| E03 | Pretrained, GoPro, tile 720 | 33.23 dB |
| E04 | Pretrained, GoPro, full-frame fp16 | **32.92 dB / 0.961, khớp paper** |
| E05 | Quét kích thước tile (112 ảnh) | tile 384 hơn full-frame +0.68 dB |

### P1. Baseline trên GoPro ✅ (Mục 3)

So sánh Restormer với các model khác, **cùng giao thức** (full-frame fp16 trên 1111 ảnh, cùng script đánh giá).

| ID | Model | Lý do chọn |
|---|---|---|
| E06 ✅ | MPRNet (CVPR 2021, cùng nhóm tác giả, CNN đa tầng) | Baseline chính trong bảng của paper Restormer. **32.658 dB / 0.9589** (paper 32.66 / 0.959), 20.1 M params, 759 GFLOPs, 1,87 s/ảnh |
| E07 ✅ | NAFNet-width64 + TLC (ECCV 2022, CNN đơn giản, không attention) | Model mạnh, ra sau Restormer, đối chứng "có cần Transformer không". **33.710 dB / 0.9668** (readme 33.7103 / 0.9668), 67.9 M params, 63 GFLOPs, 0,66 s/ảnh |
| E07b ✅ | Params + GFLOPs @256² của ba model (GPU) | Restormer 26.1 M / 154.9; MPRNet 20.1 M / 759.4; NAFNet 67.9 M / 63.0 |
| E07c ✅ | (bổ sung) NAFNet không TLC, 112 ảnh | TLC đóng góp **+0.55 dB**; không TLC vẫn hơn Restormer full-frame +0.17 dB |
| E07d ✅ | (bổ sung) NAFNet + TLC ở fp32, 112 ảnh | fp16 vs fp32: −0.0003 dB, fp16 an toàn |

Mỗi model ghi PSNR, SSIM, số tham số, FLOPs (256×256) và thời gian/ảnh → bảng chính của báo cáo (`results/P1_baselines_gopro.{csv,md}`, chi tiết `docs/09_baselines_gopro.md`).
Repo baseline clone vào `BTL/baselines/<tên>/` và chỉ dùng để load kiến trúc.

**Kết quả (cùng giao thức full-frame fp16, 1111 ảnh): NAFNet 33.71 > Restormer 32.92 > MPRNet 32.66 dB**, cả ba khớp số công bố ≤ 0.02 dB. NAFNet hơn Restormer +0.79 dB (CI [0.73, 0.85], 87% ảnh), với 2,5× ít FLOPs và 2,1× nhanh hơn;
Restormer hơn MPRNet +0.26 dB (81,8% ảnh). Trên 112 ảnh, phần lớn khoảng cách NAFNet–Restormer (+0.72 dB) đi cùng với TLC (thống kê cục bộ lúc test, +0.55 dB): NAFNet + TLC ≈ Restormer tile 384 (+0.04 dB, không phân biệt được); mới là tương quan, E10 sẽ kiểm tra thêm.

### P2. Củng cố kết quả tile ⏳ (Mục 4–5)

| ID | Nội dung | Câu hỏi trả lời |
|---|---|---|
| E08 | Tile không chồng lấn (overlap 0), các kích thước 256/384/512/720 (112 ảnh) | Gain do cửa sổ nhỏ hay do lấy trung bình vùng chồng lấn? |
| E09 | Tile 384/64 trên đủ 1111 ảnh | Xác nhận kết quả trên tập độc lập với tập chọn tham số |
| E10 | Tile cho baseline (NAFNet/MPRNet) trên 112 ảnh | Hiện tượng có riêng ở Restormer (attention toàn cục) không? CNN thuần lẽ ra ít bị ảnh hưởng |

### P3. Thí nghiệm có train: ablation với model nhỏ ⏳ (Mục 4)

Model nhỏ: Restormer `dim 24, num_blocks [2,3,3,4], refinement 2` (~3.8M param, xem E01).
Train trên **toàn bộ 16 824 patch GoPro**, patch 128, batch 8, ~20k iter (~2 giờ/run).
Đánh giá: 112 ảnh test (tập con E05), full-frame.
Tất cả biến thể giữ nguyên mọi thứ khác, chỉ đổi **một** yếu tố.

| ID | Biến thể | Giả thuyết |
|---|---|---|
| E11 | Baseline nhỏ, L1 (2 seed) | Mốc so sánh + ước lượng độ dao động giữa các seed |
| E12 | L1 + FFT loss (thực + ảo) | Blur làm mất tần số cao, L1 thiên về tần số thấp → loss tần số giúp khôi phục cạnh |
| E13 | GDFN → FFN thường (bỏ gating + depthwise conv) | Đóng góp của GDFN (ablation có trong paper) |
| E14 | MDTA → attention theo kênh không có depthwise conv / hoặc bỏ attention | Đóng góp của MDTA |
| E15 | (tuỳ chọn) learning rate 1e-4 / 3e-4 / 1e-3 | Độ nhạy với LR |

Phần mở rộng (loss, block mới) đặt trong `BTL/ext/`, được đăng ký vào basicsr bằng `scripts/train_ext.py`.

### P4. Phân tích ⏳ (Mục 5)

- Ảnh minh hoạ: tốt nhất / tệ nhất / failure case (crop phóng to, bản đồ sai số).
- Phân tích phổ tần số: output vs GT (liên quan E12).
- Bảng accuracy–complexity: PSNR vs params / FLOPs / thời gian (Restormer, baseline, model nhỏ, các tile).
- Giải thích hiện tượng tile (E05, E08, E10).

### P5. Denoising (tuỳ chọn, nếu còn thời gian) ⏳

Gaussian color denoising (CBSD68, Kodak24; σ = 15/25/50) với checkpoint đã có, cùng một baseline (DnCNN/FFDNet).

### P6. Báo cáo + slide + README ⏳ (Mục 1, 6)

- Báo cáo: bài toán, kiến trúc (MDTA, GDFN, progressive learning), loss, khác biệt so với baseline, kết quả P0–P4.
- Slide trình bày.
- README ở gốc `BTL/`: cách cài, cách chạy lại từng experiment.

## Thứ tự chạy

P1 (E06, E07) → P2 (E08–E10) → P3 (E11–E14, mỗi run ~2 giờ) → P4 → P6. P5 nếu còn thời gian.
