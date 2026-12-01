# Kế hoạch thực hiện BTL

Cập nhật: 2026-12-01 (P3 xong, trừ E15 tuỳ chọn; P4 xong; P5 xong; P6 xong). Trạng thái: ✅ xong · 🔄 đang chạy · ⏳ chưa làm · ⛔ bỏ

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
Restormer hơn MPRNet +0.26 dB (81,8% ảnh). Trên 112 ảnh, phần lớn khoảng cách NAFNet–Restormer (+0.72 dB) đi cùng với TLC (thống kê cục bộ lúc test, +0.55 dB): NAFNet + TLC ≈ Restormer tile 384 (+0.04 dB, không phân biệt được); mới là tương quan; E10 (P2) cho thấy NAFNet không TLC + tile 384 ≈ NAFNet + TLC, và E09 trên 1111 ảnh: NAFNet + TLC hơn Restormer tile 384 chỉ +0.069 dB.

### P2. Củng cố kết quả tile ✅ (Mục 4–5)

| ID | Nội dung | Câu hỏi trả lời | Kết quả |
|---|---|---|---|
| E08 ✅ | Tile không chồng lấn (overlap 0), các kích thước 256/384/512/720 (112 ảnh, fp32) | Gain do cửa sổ nhỏ hay do lấy trung bình vùng chồng lấn? | "Overlap 0" với cửa sổ cuối dịch lùi vẫn còn chồng lấn (25-54% pixel ở tile 384/512; 720/0 trùng 720/64 từng bit); giảm overlap làm giảm 0.06-0.22 dB nhưng vẫn hơn full-frame +0.29 đến +0.59 dB |
| E08b ✅ | (bổ sung) tile **rời nhau hoàn toàn** (`--last_window partial`), 112 ảnh | Như trên, tách sạch | **Cửa sổ nhỏ chiếm 50-75% gain** (tile rời nhau vẫn +0.34/+0.47/+0.40/+0.21 dB ở 256/384/512/720 so với full-frame); phần "trung bình" (+0.33/+0.21/+0.19/+0.07) thực chất vá thiệt hại sát đường nối (rời nhau mất 1.4-2.4 dB trong 8 px quanh đường nối; ≥ 64 px cách đường nối rời nhau = overlap) |
| E09 ✅ | Tile 384/64 trên đủ 1111 ảnh | Xác nhận kết quả trên tập độc lập với tập chọn tham số | **33.641 dB / 0.9661**: +0.723 dB so với full-frame E04 (CI [+0.670, +0.776], 94,9% ảnh, 11/11 sequence), **+0.728 dB trên 999 ảnh không dùng để chọn tile 384**; hơn E03 +0.413 dB; vẫn kém NAFNet + TLC 0.069 dB (CI [+0.042, +0.097]) |
| E10 ✅ | Tile cho baseline (NAFNet không TLC / MPRNet) trên 112 ảnh | Hiện tượng có riêng ở Restormer (attention toàn cục) không? | **Không**: tile 384/64 cho NAFNet +0.519 dB, MPRNet +0.541 dB (Restormer +0.676); tile 720/64: +0.256 / +0.300 (Restormer +0.287). Giả thuyết "CNN thuần ít bị" bị bác bỏ; cả hai baseline đều có pooling toàn cục trong channel attention. NAFNet không TLC + tile 384 ≈ NAFNet + TLC (−0.03 dB) |

Chi tiết: `docs/10_tile_ablation.md`, `results/P2_*.csv`, `results/P2_summary.md`, `results/P2_E08_overlap.png`, `results/P2_E10_baselines.png`.

**Kết luận P2:** gain của tiling ở thời điểm test (+0.72 dB trên 1111 ảnh) chủ yếu do **cửa sổ nhỏ hơn** (phù hợp với giả thuyết lệch thống kê toàn cục theo kênh giữa patch train và ảnh test; chưa chứng minh trực tiếp), không do ensemble ở vùng chồng, và **không riêng Restormer** (NAFNet/MPRNet cũng được lợi cùng cỡ; Restormer nhỉnh hơn +0.14-0.16 dB ở tile 384).
Đây là cải thiện lúc suy luận, không phải model tốt hơn: số so với paper vẫn là full-frame (E04: 32.918 dB).

### P3. Thí nghiệm có train: ablation với model nhỏ ✅ (Mục 4)

Model nhỏ: Restormer `dim 24, num_blocks [2,3,3,4], refinement 2` (3.813M param, 21.65 GFLOPs @256², xem E01).
Train trên **toàn bộ 16 824 patch GoPro**, patch 128, batch 8, **20k iter** (≈ 1 h 40/run; đo bằng smoke test E11a: 0.29 s/iter), cùng số iter cho mọi run.
Đánh giá: 112 ảnh test (tập con E05), full-frame fp16 (giao thức E04/E05). Tất cả biến thể giữ nguyên mọi thứ khác, chỉ đổi **một** yếu tố (`diff` config trong `docs/11_training_ablation.md`).

| ID | Biến thể | Giả thuyết | Kết quả (PSNR 112 ảnh; Δ so với trung bình E11) |
|---|---|---|---|
| E11 ✅ | Baseline nhỏ, L1 (2 seed: 100, 200) | Mốc so sánh + ước lượng độ dao động giữa các seed | **27.322 / 27.474 dB** (SSIM 0.8951 / 0.8971); **seed spread 0.152 dB** (s = 0.107, 1 bậc tự do), seed 200 tốt hơn ở 86,6% ảnh: CI theo ảnh *không* phải noise floor |
| E12 ✅ | L1 + 0.1·FFT loss (thực + ảo, theo MIMO-UNet) | Loss tần số giúp khôi phục cạnh | 27.401 dB, **Δ = +0.002** (0.01 × spread; nằm giữa hai seed) → **không phân biệt được với noise**, giả thuyết không được ủng hộ. Số hạng FFT chiếm ~5-6 × L1 (chuẩn hoá `backward`); `ortho` chưa chạy |
| E13 ✅ | GDFN → FFN thường (bỏ gating + depthwise conv) | Đóng góp của GDFN | 27.068 dB, **Δ = −0.330** (2.2 × spread, thấp hơn cả hai seed), **−18,1% params, −20,9% GFLOPs** → **trên noise, được ủng hộ** (lẫn với capacity) |
| E14 ✅ | MDTA không depthwise conv trên Q/K/V (giữ attention theo kênh) | Đóng góp của MDTA | 27.307 dB, **Δ = −0.091** (0.6 × spread; −1,3% params) → **không phân biệt được với noise** |
| E11c ✅ | (bổ sung) cùng 5 checkpoint, tile 384/64 fp32 | Delta có còn đúng với cách suy luận khác? | Tile cho +0.52 đến +0.71 dB cho mọi model (hiện tượng P2); E12 +0.03, E13 −0.48, E14 −0.13 so với trung bình E11 (spread 0.207): **kết luận không đổi** |
| E15 ⏳ | (tuỳ chọn) learning rate 1e-4 / 3e-4 / 1e-3 | Độ nhạy với LR | Chưa làm (ngoài phạm vi P3 đã giao); ứng viên khác: seed thứ ba cho E11 để siết noise floor |

Chi tiết: `docs/11_training_ablation.md`, `results/P3_ablation.{csv,md,png}`, `results/P3_paired_tests.csv`, `results/P3_tile384_supplement.{csv,md}`.
Phần mở rộng (loss, block mới) nằm trong `BTL/ext/`, được đăng ký vào basicsr bằng `scripts/train_ext.py`.

**Kết luận P3:** ở ngân sách 20k iter, chỉ **GDFN → FFN thường (−0.33 dB)** vượt noise floor giữa hai seed (0.15 dB); loss FFT và dwconv của MDTA cho khác biệt **nhỏ hơn dao động giữa seed**, nên không kết luận được hiệu ứng bằng 0 hay khác 0 (n = 2 seed, 1 bậc tự do).

### P4. Phân tích ✅ (Mục 5)

Không chạy model mới: mọi hình/bảng dựng từ PNG output và `metrics.json` / `per_image.csv` đã có (script CPU `scripts/p4_*.py`, đọc từng ảnh một).

| Việc | Kết quả |
|---|---|
| Ảnh minh hoạ (input, GT, Restormer full-frame, tile 384, MPRNet, NAFNet; crop phóng to; bản đồ sai số cùng thang màu) | 5 ảnh chọn theo luật từ `per_image.csv`: gain lớn nhất (`GOPR0881_11_01-000229`, +13.27 dB so với input), điển hình (`GOPR0385_11_01-003062`), khó nhất (`GOPR0384_11_05-004081`), tile thua nhiều nhất (`GOPR0384_11_00-000086`, −6.24 dB), tile hơn nhiều nhất (`GOPR0854_11_00-000080`: full-frame Restormer/MPRNet gần như không khử mờ, tile/TLC +6 dB) |
| Lỗi của tile (57/1111 ảnh = 5.1% thua full-frame) | Là các **ảnh gần sắc**: gain của tile giảm đơn điệu từ +1.0 dB (mờ nặng) xuống −0.14 dB (gần sắc), 85% ảnh gần sắc bị thua; 37/57 thua ≤ 0.25 dB, chỉ 8 ảnh thua > 1 dB (sai số cấu trúc trong **một cửa sổ**, không ở đường nối, không phải lệch màu/độ sáng). 29/57 nằm ở `GOPR0396` (thua nhẹ), các ca thua lớn ở `GOPR0384` |
| Phổ tần số (112 ảnh; 1111 cho 4 model lớn) | Tile giảm sai số ở mọi dải bước sóng (−7% đến −18%, nhiều nhất ở 4-8 px) mà không đổi phổ công suất; loss FFT (E12) đổi sai số mỗi dải trong ±3%, cùng cỡ chênh giữa hai seed E11, tổng không đổi (gợi ý nhỏ, chưa kết luận: dịch 2-4% sai số từ dải mịn sang dải thô) |
| Accuracy–complexity (không trộn 1111 và 112 ảnh trên một trục) | NAFNet + TLC tốt nhất về PSNR / GFLOPs / giây (33.710 dB, 63 GFLOPs, 0,66 s) nhưng nhiều tham số nhất; Restormer tile 384 đổi 3,3× thời gian lấy +0.72 dB; model nhỏ P3 kém Restormer ~5.4 dB (20k iter) với 6,9× ít tham số |
| Giải thích tile | 12 quan sát đã đo (cửa sổ nhỏ, không phải ensemble/precision, không riêng Restormer, phụ thuộc độ mờ, giảm sai số ở mọi dải) + cơ chế lệch thống kê toàn cục theo kênh train/test: **vẫn là giả thuyết** (chưa đo trực tiếp), kèm các thí nghiệm kiểm chứng đề xuất |

Chi tiết: `docs/12_analysis.md`, `results/figures/P4_*.png`, `results/P4_*.{csv,md}`.

### P5. Denoising ✅

Gaussian color denoising, σ = 15/25/50, chỉ đánh giá checkpoint (không train). Chi tiết: [13](13_denoising.md), `results/P5_*`.

| ID | Nội dung | Kết quả |
|---|---|---|
| E16 ✅ | Restormer blind, CBSD68 / Kodak24 / McMaster / Urban100 | khớp Bảng 5 paper ±0.005 dB (12/12 ô) |
| E16b ✅ | Restormer non-blind | chỉ hơn blind +0.004…+0.079 dB |
| E16c ✅ | Restormer blind fp16 | lệch fp32 ≤ 0.0025 dB/ảnh; nhanh ~2.1× |
| E16d ✅ | Script test + evaluate gốc của Restormer | 440/440 ảnh giống hệt wrapper |
| E17 ✅ | DRUNet (DPIR @ `15bca3fc`), giao thức chính thức | khớp công bố ≤ 0.017 dB; Restormer hơn +0.08…+0.40 dB (626/630 cặp), chậm 4–6×, VRAM 7–10× |
| E17b ✅ | DRUNet cả ảnh một lần | kém 0.06–0.33 dB khi phải pad |
| E18 / E18b ✅ | Kodak24 bản crop 500×500 | thấp ~0.12–0.15 dB: bẫy dữ liệu, dùng bản gốc 768×512 |

### P6. Báo cáo + slide + README ✅ (Mục 1, 6)

| Sản phẩm | File | Nội dung |
|---|---|---|
| README gốc (trang chủ GitHub) | `README.md` | Tóm tắt + bảng kết quả chính, cấu trúc repo, cài đặt (env, patch, dữ liệu, checkpoint, baseline theo commit), **bảng ID → lệnh → tài liệu → kết quả cho E01–E18**, quy ước log, phần cứng và thời gian |
| Báo cáo (tiếng Việt) | `report/report.md` (+ `report/report.pdf`, dựng bằng `scripts/md_to_pdf.py`) | Bài toán, kiến trúc (MDTA, GDFN, progressive learning, loss), baseline, thiết lập, kết quả P0–P1, tile (P2), ablation (P3), phân tích (P4), denoising (P5), giới hạn, kết luận, tài liệu tham khảo; có bảng đối chiếu tiêu chí chấm |
| Slide | `report/slides.md` (Marp, 22 slide, có ghi chú người nói) | Mỗi tiêu chí chấm có một khối slide; hình lấy từ `results/` |
| Chuẩn bị hỏi đáp | `report/qa_prep.md` | 23 câu hỏi dự kiến + trả lời ngắn dựa trên số liệu của nhóm |

Thông tin sinh viên/môn/lớp đã điền (không ghi giảng viên). Slide chưa được render (Marp không có sẵn offline); xem [README.md](README.md) mục "Việc còn lại".

## Thứ tự chạy

P1 (E06, E07) → P2 (E08–E10) → P3 (E11–E14, mỗi run ~1,7 giờ; ✅) → P4 (✅) → P6 (✅) → P5 (✅, gộp vào báo cáo).
