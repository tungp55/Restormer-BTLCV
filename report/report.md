# Restormer cho khử mờ chuyển động và khử nhiễu: tái lập, so sánh baseline, ablation và phân tích

**Bài tập lớn môn Thị giác máy tính** — đề tài: *Image Denoising and Deblurring using Transformer-based Image Restoration* (Restormer, CVPR 2022)

| | |
|---|---|
| Sinh viên | Phạm Quang Tùng |
| Môn học / lớp | Thị giác máy tính / Khoa học máy tính 37 |
| Mã nguồn | https://github.com/tungp55/Restormer-BTLCV (nhánh `btl`) |
| Phạm vi | **Motion deblurring (GoPro)**: tái lập, baseline, ablation, phân tích (mục 5–8). **Gaussian color denoising** (CBSD68, Kodak24, McMaster, Urban100): tái lập + baseline DRUNet, chỉ đánh giá (mục 9) |

---

## Tóm tắt

Báo cáo trình bày việc tìm hiểu, chạy lại và mở rộng Restormer — một Transformer cho khôi phục ảnh độ phân giải cao — trên hai bài toán của đề tài: khử mờ chuyển động (tập GoPro, 1111 ảnh test 1280×720; trọng tâm) và khử nhiễu Gaussian màu (chỉ đánh giá), chạy hoàn toàn trên một GPU laptop 8 GB. Công việc gồm năm phần:

1. **Tái lập kết quả của paper bằng checkpoint công bố.** Suy luận full-frame, fp16: **32.918 dB / SSIM 0.9611**, khớp số của paper (32.92 / 0.961) trong ±0.002 dB. Suy luận tile 720 (E03) cho 33.228 dB, cao hơn paper 0.31 dB nhưng đó là hiệu ứng của cách suy luận, không phải model tốt hơn.
2. **So sánh với hai baseline cùng giao thức** (full-frame fp16, 1111 ảnh): MPRNet 32.658 dB, NAFNet-w64 (có TLC) **33.710 dB** — cả hai khớp số công bố trong ≤ 0.02 dB. NAFNet hơn Restormer +0.79 dB với ít FLOPs hơn 2.5× và nhanh hơn 2.1×.
3. **Thí nghiệm thay đổi tham số / thành phần.** (a) Kích thước tile lúc suy luận: tile 384/64 cho **+0.72 dB** trên 1111 ảnh so với full-frame; thí nghiệm tile rời nhau cho thấy phần lớn gain là do *cửa sổ nhỏ hơn*, và baseline NAFNet/MPRNet cũng được lợi cùng cỡ. (b) Tự train Restormer nhỏ (3.8 M tham số, 20k iter) và đổi đúng một yếu tố mỗi lần, có đo độ dao động giữa hai seed (0.15 dB): **GDFN → FFN thường mất 0.33 dB** (vượt dao động seed); thêm loss FFT (+0.00 dB) và bỏ depthwise conv của MDTA (−0.09 dB) **không phân biệt được với nhiễu**.
4. **Phân tích**: ảnh định tính, 57/1111 ảnh mà tile thua full-frame (chủ yếu là ảnh gần sắc), phổ tần số, đánh đổi độ chính xác – độ phức tạp.
5. **Khử nhiễu Gaussian màu** (σ = 15/25/50 trên CBSD68, Kodak24, McMaster, Urban100): Restormer blind và non-blind **khớp Bảng 5 của paper trong ±0.005 dB** ở cả 12 ô; so với baseline CNN **DRUNet** (cùng nhiễu, cùng giao thức) Restormer hơn **+0.08 đến +0.40 dB** (thắng 626/630 cặp ảnh–σ), khoảng cách lớn nhất ở Urban100 và tăng theo σ, nhưng chậm hơn ~4–6× và tốn VRAM hơn ~7–10× ở fp32.

Các giới hạn quan trọng (mục 10): không train được model đầy đủ (26.1 M, chỉ vừa batch 2×128 trên 8 GB, không chạy được progressive learning); model nhỏ chỉ train 20k iter (~1/70 số mẫu của lịch train trong paper) nên chỉ so được *tương đối* giữa các biến thể; chỉ 2 seed cho baseline nhỏ; cơ chế giải thích hiện tượng tile mới là **giả thuyết** chưa kiểm chứng trực tiếp; phần denoising chỉ đánh giá checkpoint công bố (không train, không ablation, một lần lấy mẫu nhiễu).

Mọi con số trong báo cáo lấy từ `results/*.md|csv` hoặc `runs/*/metrics.json` (các số chính đã được đối chiếu lại với các file này).

### Đối chiếu với tiêu chí chấm (`instruction.txt`)

| # | Tiêu chí | Nơi trả lời trong báo cáo |
|---|---|---|
| 1 | Hiểu mô hình và bài toán (problem, kiến trúc, thành phần mới, loss, khác baseline) | Mục 1, 2, 3 |
| 2 | Cài đặt và chạy được (môi trường, dataset, checkpoint, train/inference, log, tái lập) | Mục 4, Phụ lục B, `README.md` |
| 3 | Thực nghiệm định lượng (metric đúng, baseline vs model, bảng rõ) | Mục 5, 6, 9 |
| 4 | ≥ 2 thí nghiệm đổi hyperparameter / thành phần | Mục 6 (kích thước tile, overlap, kiểu cửa sổ) và mục 7 (loss, GDFN, MDTA) |
| 5 | Phân tích (vì sao tốt/xấu, failure case, ưu/nhược, accuracy–complexity) | Mục 8, 9.4 |
| 6 | Báo cáo + slide + GitHub sạch + README + tái lập | Tài liệu này, `report/slides.md`, `report/qa_prep.md`, `README.md`, Phụ lục B |

### Mục lục

1. Giới thiệu và bài toán
2. Kiến trúc Restormer
3. Hai baseline: MPRNet và NAFNet
4. Cài đặt và khả năng tái lập
5. Kết quả định lượng: tái lập (P0) và baseline (P1)
6. Thí nghiệm tiling lúc suy luận (P2)
7. Thí nghiệm có train: ablation với Restormer nhỏ (P3)
8. Phân tích (P4)
9. Khử nhiễu Gaussian màu (P5)
10. Giới hạn
11. Kết luận
12. Tài liệu tham khảo
- Phụ lục A: ký hiệu và quy ước đọc bảng
- Phụ lục B: danh sách experiment E01–E18

---

## 1. Giới thiệu và bài toán

### 1.1. Khử mờ chuyển động

Ảnh mờ chuyển động xảy ra khi máy ảnh hoặc vật thể dịch chuyển trong lúc cảm biến phơi sáng, nên mỗi pixel của ảnh mờ là trung bình của nhiều điểm cảnh liền nhau theo quỹ đạo chuyển động. Mô hình thường dùng: ảnh mờ = (ảnh sắc ⊛ kernel mờ) + nhiễu, với kernel **không biết trước và thay đổi theo vị trí** (nền đứng yên thì sắc, vật chuyển động thì mờ theo hướng riêng). Bài toán ngược này **ill-posed**: nhiều ảnh sắc khác nhau cho cùng một ảnh mờ, nên model phải học một prior về ảnh tự nhiên (cạnh, kết cấu, chữ) để chọn lời giải hợp lý.

Dữ liệu dùng trong báo cáo là **GoPro** (Nah et al., CVPR 2017): ảnh mờ được tổng hợp bằng cách lấy trung bình nhiều khung hình sắc liên tiếp của video tốc độ cao, cặp với khung sắc ở giữa làm ground truth. Tập gồm **2103 cặp train** và **1111 cặp test** (11 sequence), kích thước 1280×720. Ta dùng ảnh `blur` (không phải `blur_gamma`) làm input, `sharp` làm target, đúng như repo Restormer.

**Metric.** PSNR (dB) tính từ MSE trên ảnh uint8 RGB, peak 255, trung bình theo ảnh; SSIM tính theo hai cách, ghi rõ ở từng bảng: **SSIM (b)** = `basicsr.calculate_ssim` của repo Restormer (bản đã sửa thành SSIM 3D, nhằm khớp hàm `ssim` của MATLAB trên ảnh RGB) — đây là số để so với paper; **SSIM (a)** = `skimage` 2D theo kênh — chỉ để tham khảo (cho số thấp hơn ~0.02 do định nghĩa khác). PSNR/SSIM là metric đúng cho bài toán khôi phục có ground truth, nhưng đều là thước đo theo pixel và không đo trực tiếp độ sắc cảm nhận.

### 1.2. Vì sao cần một Transformer "hiệu quả" cho khôi phục ảnh

- **CNN** có receptive field hữu hạn và kernel cố định sau khi train (cùng một bộ trọng số cho mọi ảnh), nên khó thích nghi nội dung và khó mô hình hoá quan hệ xa.
- **Self-attention chuẩn** (ViT) cho mỗi pixel nhìn mọi pixel khác nên rất linh hoạt, nhưng ma trận attention có kích thước (HW)×(HW): với ảnh 1280×720 (≈ 0.92 M pixel) mỗi ma trận có ≈ 8.5×10¹¹ phần tử, không khả thi. Các Transformer cho khôi phục ảnh trước đó (SwinIR, Uformer) giải quyết bằng cách tính attention trong **cửa sổ cục bộ**, đánh đổi bằng việc mất ngữ cảnh xa.

Restormer đề xuất đổi **chiều tính attention** (theo kênh, không theo pixel) để attention vừa toàn cục vừa tuyến tính theo độ phân giải, cộng thêm một feed-forward có cổng và một lịch train tăng dần kích thước patch (mục 2).

### 1.3. Đóng góp của bài tập lớn này

Bài tập lớn không đề xuất kiến trúc mới. Phần việc của nhóm là: (i) dựng môi trường chạy được trên GPU đời mới (RTX 4060) thay cho PyTorch 1.8 của repo gốc; (ii) tái lập số của paper và hai baseline với **một giao thức đánh giá thống nhất**; (iii) thiết kế các thí nghiệm thay đổi tham số/thành phần, gồm cả thí nghiệm **tự train** có kiểm soát nhiễu seed; (iv) phân tích nguyên nhân và các trường hợp lỗi, nêu rõ cái gì đã đo, cái gì mới là giả thuyết; (v) tái lập phần khử nhiễu Gaussian màu và so với baseline DRUNet. Mã mới nằm ở `scripts/`, `ext/`, `configs/`; **thư mục `Restormer/` không bị sửa** ngoài vài dòng tương thích trong `patches/`.

---

## 2. Kiến trúc Restormer

### 2.1. Bức tranh tổng thể

Restormer là một **U-Net 4 tầng** mà mỗi tầng là một chồng "khối Transformer". Tên các biến dưới đây theo file `Restormer/basicsr/models/archs/restormer_arch.py` (cấu hình của checkpoint công bố: `dim=48`, `num_blocks=[4,6,6,8]`, `num_refinement_blocks=4`, `heads=[1,2,4,8]`, `ffn_expansion_factor=2.66`; **26.13 M tham số**).

```
 ảnh mờ x ── conv 3×3 ──▶ Enc L1 (4 khối, C=48,  1 head) ─────────── skip ──▶ Dec L1 (4 khối, C=96) ─▶ Refine (4 khối, C=96)
                              │ Down: conv 3×3 + PixelUnshuffle                     ▲ Up: conv 3×3 + PixelShuffle        │ conv 3×3 (→3)
                              ▼                                                     │                                     ▼
                           Enc L2 (6 khối, C=96,  2 head) ──────────── skip ──▶ Dec L2 (6 khối, C=96)             (+) x ──▶ ảnh khôi phục
                              ▼                                                     ▲
                           Enc L3 (6 khối, C=192, 4 head) ──────────── skip ──▶ Dec L3 (6 khối, C=192)
                              ▼                                                     ▲
                           Latent (8 khối, C=384, 8 head) ──────────────────────────┘
```

*Hình 1. Sơ đồ rút gọn của Restormer (tự vẽ từ code). "skip" là nối kênh (`torch.cat`) giữa encoder và decoder cùng tầng; ở L3 và L2 có thêm conv 1×1 giảm kênh sau khi nối, ở L1 thì không. Mỗi head luôn có 48 kênh (48/1, 96/2, 192/4, 384/8).*

Điểm cần chú ý về cấu trúc:

- **Học phần dư toàn cục:** đầu ra = `conv(đặc trưng) + ảnh vào`, nên model chỉ phải dự đoán *phần cần sửa* (cạnh bị nhoè), không phải dựng lại cả ảnh.
- **Giảm/tăng độ phân giải bằng PixelUnshuffle/PixelShuffle** (đổi vị trí không gian sang kênh và ngược lại) thay vì pooling hay nội suy, nên không mất thông tin khi xuống tầng thấp.
- **Số pixel giảm 4× mỗi tầng xuống, kênh tăng 2×:** phần lớn khối nặng (6, 6, 8 khối) nằm ở độ phân giải thấp, là cách làm cho model cỡ này chạy được ở ảnh lớn.
- **Mọi thao tác đều là tích chập hoặc attention theo kênh** nên model chạy được với ảnh kích thước bất kỳ (chỉ cần H, W chia hết cho 8 sau khi pad); không có position embedding.

### 2.2. Khối Transformer và hai thành phần mới

Mỗi khối là kiểu "pre-norm": `x ← x + MDTA(LN(x))`, rồi `x ← x + GDFN(LN(x))`. Paper đóng góp hai module thay thế attention và FFN chuẩn:

```
          x (C×H×W)
           │
           ├──────────────────────────────┐
           ▼                              │
        LayerNorm (theo kênh, từng pixel) │
           ▼                              │
 ┌──────── MDTA ────────────────────────┐ │
 │ conv 1×1 (C → 3C)                    │ │
 │ depthwise conv 3×3 (trên 3C kênh)    │ │
 │ tách q, k, v: mỗi cái C×(H·W)        │ │
 │ chuẩn hoá L2 q, k theo trục (H·W)    │ │
 │ A = softmax( τ · q·kᵀ )   ← C×C      │ │       τ: tham số học được, mỗi head một giá trị
 │ out = A · v                          │ │
 │ conv 1×1 (C → C)                     │ │
 └──────────────────────────────────────┘ │
           ▼                              │
          (+)◀────────────────────────────┘
           │
           ├──────────────────────────────┐
           ▼                              │
        LayerNorm                         │
           ▼                              │
 ┌──────── GDFN ────────────────────────┐ │
 │ conv 1×1 (C → 2h),  h = 2.66·C       │ │
 │ depthwise conv 3×3 (2h kênh)         │ │
 │ chia đôi: x1, x2 (mỗi cái h kênh)    │ │
 │ GELU(x1) ⊙ x2          ← cổng        │ │
 │ conv 1×1 (h → C)                     │ │
 └──────────────────────────────────────┘ │
           ▼                              │
          (+)◀────────────────────────────┘
           ▼
          x'
```

*Hình 2. Khối Transformer của Restormer (tự vẽ từ code `Attention` và `FeedForward`).*

### 2.3. MDTA — Multi-Dconv head Transposed Attention

**Ý tưởng bằng lời của nhóm.** Trong self-attention chuẩn, "token" là pixel: mỗi pixel so với mọi pixel khác, ra ma trận (HW)×(HW). MDTA **chuyển vai trò**: token là **kênh**. Mỗi kênh của bản đồ đặc trưng, trải phẳng, là một vector dài HW; hai kênh "giống nhau" nếu hai vector đó có tích vô hướng lớn. Ma trận attention vì thế chỉ có kích thước C×C (trong mỗi head), **không phụ thuộc độ phân giải ảnh**; ví dụ ở model đầy đủ mỗi head luôn có 48 kênh nên ma trận là 48×48 = 2304 phần tử, so với ≈ 8.5×10¹¹ của attention theo pixel ở ảnh 1280×720.

**Cách tính (theo code).** Với mỗi head, `q, k, v ∈ ℝ^{C_h × HW}`; `q` và `k` được chuẩn hoá L2 dọc theo trục HW; `A = softmax(τ · q kᵀ) ∈ ℝ^{C_h × C_h}`; đầu ra `A · v`. Chuẩn hoá L2 làm tích vô hướng nằm trong [−1, 1], nên cần hệ số nhiệt độ τ học được (mỗi head một giá trị) để softmax đủ "nhọn".

**Vì sao chi phí tuyến tính theo độ phân giải.** `q kᵀ` tốn C_h·C_h·HW phép nhân-cộng, `A · v` cũng vậy, nên tổng là O(HW·C·C_h): tăng tuyến tính theo số pixel, so với O((HW)²·C) của attention theo pixel. Trong khi đó, mỗi phần tử của A là tích vô hướng **trên toàn bộ HW pixel**, nên thông tin của cả ảnh đi vào A: attention vẫn **toàn cục** mà không cần chia cửa sổ.

**Cách đọc đúng về tác dụng của MDTA.** `A` là một ma trận trộn kênh **do toàn ảnh quyết định** và áp dụng giống nhau lên mọi pixel: tương đương một "tích chập 1×1 thích nghi theo ảnh". Tính cục bộ-theo-vị-trí đến từ `v` và từ **depthwise conv 3×3** áp lên q, k, v (chữ "D" trong tên): conv 1×1 trộn các kênh tại mỗi pixel, conv depthwise 3×3 thêm ngữ cảnh không gian lân cận cho từng kênh, rồi attention theo kênh gom bối cảnh toàn cục. Hệ quả cần nhớ cho phần phân tích: vì `A` được tính từ **toàn bộ các pixel đưa vào**, kết quả phụ thuộc vào *vùng ảnh nào* được đưa vào model (toàn khung hay một tile); đây là gốc của hiện tượng tiling ở mục 6 (cơ chế chi tiết là giả thuyết).

Ý tưởng attention theo kênh có tiền lệ (ví dụ XCiT cho nhận dạng); đóng góp của Restormer là dùng nó, cùng depthwise conv, làm khối chính cho khôi phục ảnh.

### 2.4. GDFN — Gated-Dconv Feed-Forward Network

FFN chuẩn của Transformer là `Linear → GELU → Linear`, xử lý *từng token độc lập* (không trộn thông tin không gian). GDFN thay đổi hai điều:

1. **Cổng (gating):** conv 1×1 mở rộng kênh lên 2h rồi chia đôi, một nửa qua GELU làm "cổng" nhân với nửa còn lại: `GELU(x1) ⊙ x2` (ý tưởng GLU). Cổng quyết định thông tin nào ở mỗi vị trí được đi tiếp, giúp ức chế đặc trưng kém hữu ích.
2. **Depthwise conv 3×3 trước cổng:** FFN cũng có ngữ cảnh không gian lân cận (cục bộ), bổ sung cho attention theo kênh vốn không có tính cục bộ theo vị trí.

Hệ số mở rộng γ = 2.66 (h = 2.66·C). Lưu ý về chi phí: GDFN dùng 3·C·h + 18·h tham số mỗi khối so với 2·C·h của FFN thường cùng độ rộng, tức nặng hơn ~1.5×: khi so "GDFN vs FFN thường" (mục 7.4) chênh capacity là một yếu tố gây nhiễu.

### 2.5. Progressive learning

Model train trên patch nhỏ rẻ hơn nhưng ảnh test lớn hơn nhiều. Lịch train của paper (đọc từ `Motion_Deblurring/Options/Deblurring_Restormer.yml`, 8 GPU, tổng 300 000 iter) tăng dần kích thước patch và giảm batch để giữ ngân sách bộ nhớ:

| Giai đoạn | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Patch | 128 | 160 | 192 | 256 | 320 | 384 |
| Batch / GPU | 8 | 5 | 4 | 2 | 1 | 1 |
| Số iter | 92 000 | 64 000 | 48 000 | 36 000 | 36 000 | 24 000 |

Lập luận của paper (nhóm diễn đạt lại): model chỉ thấy patch nhỏ có thể không tổng quát tốt sang ảnh độ phân giải đầy đủ, nên cuối lịch phải thấy patch lớn; còn đầu lịch dùng patch nhỏ để học nhanh với batch lớn. Với ta, điều này có hai hệ quả: (a) model đầy đủ **không train lại được** trên 8 GB (E01: chỉ vừa batch 2×128 ở fp32), nên P3 dùng model nhỏ với patch cố định 128; (b) khoảng cách giữa patch train (128–384) và ảnh test 1280×720 là điểm yếu tiềm tàng mà mục 6 sẽ đo.

### 2.6. Hàm mất mát và tối ưu

- **Loss:** L1 giữa ảnh khôi phục và ground truth, `L = mean |R − Y|` (cấu hình `pixel_opt: L1Loss`). L1 thường cho kết quả sắc hơn L2 vì không bình phương sai số lớn, và PSNR vẫn tối ưu tốt. **Không có loss tần số, loss cảm nhận hay GAN.**
- **Tối ưu:** AdamW, lr 3·10⁻⁴, weight decay 10⁻⁴, β = (0.9, 0.999); lr giữ 3·10⁻⁴ trong 92k iter đầu rồi giảm theo cosine xuống 10⁻⁶ trong 208k iter sau (30.7% / 69.3%); cắt gradient (`use_grad_clip`); tăng cường dữ liệu: lật và xoay (`geometric_augs`).

### 2.7. Điểm khác so với hai baseline

| | **MPRNet** (CVPR 2021) | **NAFNet** (ECCV 2022) | **Restormer** (CVPR 2022) |
|---|---|---|---|
| Cấu trúc | 3 stage nối tiếp (2 encoder-decoder + 1 nhánh giữ độ phân giải gốc) | 1 U-Net, khối đơn giản | 1 U-Net, khối Transformer |
| Cách gom ngữ cảnh toàn cục | Channel attention: global average pool → trọng số kênh | Simplified channel attention: global average pool → trọng số kênh | **MDTA**: attention C×C tính từ mọi pixel |
| Phi tuyến | PReLU | **Không có** (thay bằng SimpleGate: chia đôi kênh rồi nhân) | GELU trong cổng GDFN |
| Loss | Charbonnier + 0.05 × edge loss, ở mỗi stage | PSNR loss | L1 |
| Tham số (đo của nhóm) | 20.13 M | 67.89 M | 26.13 M |
| GFLOPs @256² (đo của nhóm) | 759.4 | 63.0 | 154.9 |

Nói gọn: MPRNet đạt chất lượng nhờ *nhiều stage + giám sát trung gian*; NAFNet nhờ *bỏ hết phần phức tạp* (kể cả hàm kích hoạt) để mô hình đơn giản, nhanh, train bằng recipe riêng; Restormer nhờ *attention toàn cục tuyến tính + FFN có cổng*. Cả ba đều có một phép gom thống kê toàn cục theo kênh (pooling hoặc MDTA) — điểm này quan trọng ở mục 6.

---

## 3. Hai baseline: MPRNet và NAFNet

Hai baseline được chọn vì hai lý do khác nhau. **MPRNet** (cùng nhóm tác giả) là baseline chính trong bảng GoPro của paper Restormer, nên có số công bố để kiểm tra. **NAFNet** (ra sau Restormer) là baseline mạnh **không có attention**, dùng để trả lời câu hỏi "có cần Transformer không?".

**MPRNet** (Zamir et al., 2021). Khử mờ qua 3 stage: hai stage đầu là encoder-decoder (tầm nhìn rộng, độ phân giải thấp dần), stage cuối là nhánh ở độ phân giải gốc (chi tiết). Giữa các stage có *supervised attention module* (dùng chính đầu ra từng stage, được giám sát bằng ground truth, để tạo bản đồ chú ý) và *cross-stage feature fusion*. Mỗi khối là *channel attention block* (global average pool → trọng số kênh). Loss tính trên đầu ra của **cả ba stage**: Charbonnier + 0.05 × edge loss. Checkpoint GoPro công bố: 32.66 dB / 0.959.

**NAFNet** (Chen et al., 2022). Quan sát chính: các thành phần "chuẩn" (hàm kích hoạt, attention phức tạp) có thể thay bằng phép nhân đơn giản. Khối NAFBlock gồm LayerNorm, conv 1×1, depthwise conv 3×3, **SimpleGate** (chia đôi kênh, nhân hai nửa, thay cho GELU/ReLU) và **Simplified Channel Attention** (global average pool → conv 1×1 → nhân lại). Cấu hình GoPro: width 64, encoder [1,1,1,28], giữa 1, decoder [1,1,1,1]. Loss: PSNR loss. Train 400k iter, AdamW lr 10⁻³, patch 256. Checkpoint công bố: 33.69 dB (paper) / 33.7103 / 0.9668 (readme).

**TLC (Test-time Local Converter, Chu et al. 2022).** Ở cấu hình test chính thức, NAFNet chạy dạng **`NAFNetLocal`**: thay `AdaptiveAvgPool2d(1)` trong channel attention bằng trung bình theo **cửa sổ cục bộ** có kích thước cố định (≈ 384 px ở độ phân giải ảnh, tức 1.5× patch train 256), vì model được train trên patch 256 nhưng test trên ảnh 1280×720: thống kê toàn cục lấy trên vùng lớn hơn nhiều so với lúc train. Vậy **số công bố 33.69 dB của NAFNet là của bản có TLC**, nên ta chạy TLC bật và cũng đo bản không TLC (E07c). TLC có cùng động cơ với hiện tượng tiling của Restormer (mục 6).

---

## 4. Cài đặt và khả năng tái lập

### 4.1. Phần cứng và phần mềm

| Hạng mục | Giá trị |
|---|---|
| GPU | NVIDIA RTX 4060 Laptop, **8 GB VRAM** (driver 580.178.04) |
| CPU / RAM | Intel Core i7-14650HX / **14 GB RAM** |
| HĐH, Python | Ubuntu, Python 3.10.20 (conda env `restormer`) |
| PyTorch | **2.5.1 + CUDA 12.4** (repo gốc dùng PyTorch 1.8 + CUDA 10.2, không chạy được trên kiến trúc Ada) |
| Repo gốc | `swz30/Restormer` @ `68dc6ac` (không sửa); thay đổi tương thích nằm trong `patches/restormer_local_changes.patch` |

Các chỗ phải xử lý để chạy được (chi tiết: `docs/01_setup_env.md`):

- Cài PyTorch 2.5.1/cu124 thay bản cũ; `numpy<2`; `tensorboard` thay `tb-nightly`.
- `python setup.py develop` của `basicsr` **bị lỗi** với setuptools mới, nên thêm thư mục repo vào `sys.path` bằng file `.pth` (không build CUDA extension, Restormer không cần). **Không** `pip install basicsr` từ PyPI vì bản trong repo đã bị tác giả sửa (thêm `ImageCleanModel`, `Dataset_PairedImage` có progressive learning).
- `np.int` đã bị xoá khỏi NumPy mới → đổi thành `int` trong 3 script `generate_patches_*.py` (đúng nội dung của file patch; file thứ tư `basicsr/version.py` là file sinh tự động, chỉ đổi hash và thời gian).
- `train.sh` gọi `torch.distributed.launch` với 8 GPU; với 1 GPU gọi thẳng `python basicsr/train.py -opt <yml> --launcher none`.
- Gói thêm cho baseline: `fvcore`, `ptflops` (chỉ để đối chiếu FLOPs). Số FLOPs chính thức lấy từ `torch.utils.flop_counter.FlopCounterMode` (1 multiply-add = 1 FLOP) trong `scripts/model_complexity.py`.

### 4.2. Dữ liệu

`GOPRO_Large.zip` (≈ 9.5 GB) tải từ bản của tác giả dataset trên Hugging Face (link Google Drive của repo hay vượt quota). Sắp xếp lại bằng `scripts/organize_gopro.py` thành cấu trúc phẳng `input/` + `target/`; cắt patch train bằng script gốc của repo (`generate_patches_gopro.py`): **patch 512×512, overlap 256 → 16 824 patch**; tập val = center crop 256×256 của 1111 ảnh test. Hai tập con dùng cho thử nghiệm nhanh (`scripts/make_subset.py`, symlink): `GoPro_sub2k` (2000 patch) và `GoPro_sub100` (100 crop val). Hướng dẫn từng bước: `docs/02_download_data.md`, `docs/03_prepare_gopro.md`.

**Tập con 112 ảnh.** Phần lớn thí nghiệm so sánh biến thể (tile, baseline tile, ablation train) chạy trên **112 ảnh = mỗi ảnh thứ 10 của danh sách test** (`runs/E05_gopro_tile_sweep/subset_files.txt`) để tiết kiệm thời gian. PSNR trên 112 ảnh thấp hơn trên 1111 ảnh khoảng 0.1 dB cho cùng một model, nên **không bao giờ trộn hai tập trên cùng một so sánh**; mỗi bảng ghi rõ số ảnh.

### 4.3. Checkpoint

| Model | Nguồn | Kiểm tra |
|---|---|---|
| Restormer (motion deblurring) | Google Drive của tác giả, tải bằng trình duyệt → `Motion_Deblurring/pretrained_models/motion_deblurring.pth` | `load_state_dict(strict=True)` OK, 26.13 M tham số |
| Restormer 12 checkpoint khác (denoising, defocus, deraining) | mirror Hugging Face `deepinv/Restormer` | SHA-256 khớp hash LFS; load `strict=True` OK (`scripts/verify_checkpoints.py`) |
| MPRNet GoPro | repo `swz30/MPRNet` @ `43feb2a`, tải bằng `gdown` | SHA-256 ghi trong `baselines/README.md`; load `strict=True` |
| NAFNet-GoPro-width64 | repo `megvii-research/NAFNet` @ `2b4af71`, tải bằng `gdown` | SHA-256 ghi trong `baselines/README.md`; load `strict=True` |

Cả 13 checkpoint Restormer chỉ chứa khoá `params` (weight đã xuất, không có optimizer), nên **không resume train từ chúng được**; vì vậy phần có train (P3) bắt đầu từ khởi tạo ngẫu nhiên.

### 4.4. Giao thức đánh giá thống nhất

- Đọc PNG → chia 255 → reflect-pad lên bội số của model (8 cho Restormer/MPRNet, 16 cho NAFNet; ảnh 1280×720 chia hết nên không pad) → **một lần forward cho cả khung hình** dưới `torch.autocast(float16)` (trọng số vẫn fp32) → clamp [0,1] → uint8 → PNG → `scripts/eval_psnr_ssim.py`.
- **Vì sao fp16:** forward full-frame fp32 của Restormer bị **CUDA OOM** trên 8 GB ngay ảnh đầu (E03, attempt đầu, giữ lại làm bằng chứng). Đã kiểm tra fp16 không làm đổi số: Restormer tile 720 fp16 vs fp32 cách nhau ≤ 0.0005 dB (E05), NAFNet + TLC fp16 vs fp32 −0.0003 dB (E07d).
- Mọi metric tính **từ chính file PNG đã lưu**, trung bình theo ảnh. So sánh hai model dùng **kiểm định ghép cặp theo ảnh**: hiệu PSNR từng ảnh d = A − B, trung bình, khoảng tin cậy 95% (t), t-test và Wilcoxon, tỷ lệ ảnh A tốt hơn. p-value hai phía, không hiệu chỉnh cho việc so nhiều cặp (ghi chú ở các bảng sát ngưỡng).
- Suy luận là tất định nên không có phương sai theo seed ở phần đánh giá; phương sai theo seed chỉ có ở phần train (mục 7).

### 4.5. Quy ước log

Mọi lần chạy đi qua `scripts/run.sh <EXP_ID> -- <lệnh>`; mỗi lần chạy là một **attempt** không bao giờ bị ghi đè:

```
runs/<EXP_ID>/<YYYY-mm-dd_HH-MM-SS>/
  command.sh  config.yml  env.txt  meta.json  stdout.log (mỗi dòng có timestamp)
  metrics.json  per_image.csv  (cùng các file phụ: timing, VRAM, loss_curve, ...)
results/experiments.csv     # một dòng cho mỗi attempt (cột valid=yes/no)
```

`env.txt` ghi ngày, host, GPU, driver, phiên bản torch, git hash, `pip freeze`. **Chỉ attempt `valid=yes` được dùng trong báo cáo.** Hiện có **46 attempt, 39 hợp lệ**; 7 attempt `valid=no`: 1 lần OOM của E03 (full-frame fp32) và 6 smoke test của P3 (E11a, gồm một lần cố ý kill để thử resume). Chi tiết: `docs/00_logging.md`.

### 4.6. Thời gian chạy

Tổng thời gian đo bởi `run.sh` cho các attempt hợp lệ là **≈ 15.3 giờ** (GPU laptop dùng chung, các lần chạy tuần tự):

| Giai đoạn | Việc | Thời gian (giờ) |
|---|---|---|
| P0 | E02 (smoke train 3k iter), E03, E04, E05 (E01 benchmark ngắn, không đo giờ) | 2.9 |
| P1 | E06, E07, E07b/c/d | 1.4 |
| P2 | E08, E08b, E09, E10 | 3.0 |
| P3 | E11 (2 seed), E12, E13, E14, E11c | 8.1 |
| P4 | phân tích CPU trên PNG/CSV có sẵn, không qua `run.sh` | (vài phút mỗi script) |

Tốc độ train model nhỏ: 0.29 s/iter (E11, E12), 0.26 (E14), 0.21 (E13); 20 000 iter ≈ 1 h 10 – 1 h 40 mỗi run.

### 4.7. Chạy lại

`README.md` ở gốc repo có bảng "ID → lệnh một dòng → tài liệu → file kết quả" cho E01–E14 và các lệnh dựng lại bảng/hình (`scripts/summarize_*.py`, `scripts/p4_*.py`). PDF của báo cáo này dựng bằng `python scripts/md_to_pdf.py report/report.md report/report.pdf`.

---

## 5. Kết quả định lượng: tái lập (P0) và baseline (P1)

### 5.1. P0: hạ tầng và tái lập số của paper

**E01 — benchmark tốc độ/VRAM (tensor ngẫu nhiên, forward + backward + AdamW).** Model đầy đủ chỉ vừa **batch 2×128 ở fp32** (0.32 s/iter, 6.3 GB), batch 4×128 ở bf16 (0.47 s/iter, 6.4 GB); mọi cấu hình lớn hơn OOM. Paper dùng 8 GPU × batch 8 = 64 ảnh/iter ở 128 px, nên train đầy đủ (300k iter, patch tới 384) trên máy này ước tính cỡ hàng tháng: **không khả thi**. Model nhỏ (dim 24, 3.8 M) chạy được cả patch 8×128 (0.31 s/iter, 6.2 GB).

**E02 — smoke test train** (model đầy đủ, 2000 patch, batch 2×128, 3000 iter, 17 phút): chạy hết pipeline (train, validate, checkpoint) trên PyTorch 2.5 + 1 GPU không sửa code train. Val PSNR 26.50 dB so với mốc identity 26.35 dB (**+0.15 dB**): model mới học được gần như ánh xạ đồng nhất, vì 3000 iter × batch 2 chỉ bằng cỡ 1/1800 số mẫu của lịch train của paper (~11 triệu mẫu). Mục đích chỉ là kiểm tra pipeline, không phải đạt kết quả.

**E03 và E04 — đánh giá checkpoint công bố trên 1111 ảnh test.**

| Cấu hình | PSNR (dB) | SSIM (b) | SSIM (a) | s/ảnh | VRAM torch (GiB) |
|---|---|---|---|---|---|
| Ảnh mờ (identity) | 25.640 | 0.8597 | 0.7903 | | |
| E03 tile 720/64, fp32 | 33.228 | 0.9633 | 0.9430 | 2.99 | 4.49 |
| **E04 full-frame, fp16** | **32.918** | **0.9611** | 0.9398 | 1.41 | 4.21 |
| **Paper** | **32.92** | **0.961** | | | |

- **E04 khớp paper trong ±0.002 dB** (SSIM +0.0001). Không nên viết "tái lập chính xác": không có MATLAB nên SSIM (b) chỉ là xấp xỉ, và không chạy được fp32 full-frame; chênh lệch cỡ 0.00x dB có thể chỉ là ngẫu nhiên.
- **E03 cao hơn paper 0.31 dB** (và cao hơn E04 0.310 dB; hiệu E04 − E03 có CI [−0.337, −0.283], E04 tốt hơn ở 67/1111 ảnh): **lý do là tiling**, không phải model tốt hơn. Đây là câu trả lời cho "vì sao E03 khác paper": paper đánh giá full-frame, còn E03 phải dùng tile vì OOM; tile 720 làm thống kê attention gần với lúc train hơn (mục 6).
- Số để so với paper là **E04**. Cải thiện so với ảnh mờ: E04 +7.28 dB.

### 5.2. P1: baseline cùng giao thức (1111 ảnh, full-frame, fp16)

| Model | PSNR (dB) | SSIM (b) | Công bố PSNR / SSIM | Params (M) | GFLOPs @256² | s/ảnh | VRAM torch (GiB) |
|---|---|---|---|---|---|---|---|
| MPRNet (E06) | 32.658 | 0.9589 | 32.66 / 0.959 | 20.13 | 759.4 | 1.87 | 4.26 |
| Restormer (E04) | 32.918 | 0.9611 | 32.92 / 0.961 | 26.13 | 154.9 | 1.41 | 4.21 |
| NAFNet-w64 + TLC (E07) | **33.710** | **0.9668** | 33.69 / 0.967 | 67.89 | **63.0** | **0.66** | 2.04 |
| (ảnh mờ) | 25.640 | 0.8597 | | | | | |

(`results/P1_baselines_gopro.{csv,md}`. Thời gian là ước lượng trên GPU laptop dùng chung, các attempt chạy khác ngày; chỉ đọc ở mức độ lớn. NAFNet "có TLC" như cấu hình test chính thức của tác giả.)

**Kiểm định ghép cặp** (PSNR từng ảnh, d = A − B; `results/P1_paired_tests.csv`):

| A − B | trung bình d (dB) | CI 95% | A tốt hơn |
|---|---|---|---|
| Restormer − MPRNet | +0.260 | [+0.231, +0.289] | 909/1111 (81.8%) |
| NAFNet − Restormer | +0.792 | [+0.731, +0.853] | 968/1111 (87.1%) |
| NAFNet − MPRNet | +1.052 | [+0.989, +1.115] | 1005/1111 (90.5%) |

**Nhận xét.**

1. **Cả ba model được tái lập trong ≤ 0.02 dB** so với số công bố, nên giao thức full-frame fp16 + bộ đánh giá của nhóm là một proxy tốt của giao thức gốc.
2. **Thứ hạng cùng giao thức: NAFNet > Restormer > MPRNet.** Restormer hơn MPRNet đúng như paper của nó; **nhưng NAFNet hơn Restormer +0.79 dB**, ít FLOPs hơn 2.5× (154.9 / 63.0), nhanh hơn 2.1× (1.41 / 0.66 s) và ít VRAM hơn, đổi lại nhiều tham số hơn 2.6×. Điều này khớp số của chính paper NAFNet (33.69 > 32.92), không phải do nhóm chạy sai: ta tái lập cả hai số.
3. **Câu "Transformer vs CNN" không quyết định kết quả trên GoPro:** một CNN đơn giản đứng trên Restormer ở cùng giao thức. Phần lớn khoảng cách này liên quan tới việc model có dùng thống kê cục bộ lúc test hay không (TLC, tiling), xem 5.3 và mục 6.
4. **FLOPs không dự đoán thời gian:** MPRNet có FLOPs gấp 4.9× Restormer nhưng chỉ chậm 1.3×; ít tham số nhất (20.1 M) nhưng chậm nhất. FLOPs đếm theo conv/matmul, không phản ánh băng thông bộ nhớ.
5. Số FLOPs của Restormer đo được 154.9 so với ≈ 140 trong paper: coi là khác công cụ/quy ước đếm (số tham số khớp), không phải khác kiến trúc; ba model được đo dưới cùng một bộ đếm nên so sánh với nhau là hợp lệ.

### 5.3. Đóng góp của TLC và kiểm tra độ chính xác (112 ảnh)

| 112 ảnh | PSNR (dB) | SSIM (b) |
|---|---|---|
| NAFNet + TLC, fp16 (E07) | 33.547 | 0.9649 |
| NAFNet + TLC, **fp32** (E07d) | 33.547 | 0.9649 |
| NAFNet **không** TLC, fp16 (E07c) | 32.999 | 0.9617 |
| Restormer tile 384/64 fp32 (E05) | 33.504 | 0.9642 |
| Restormer full-frame fp16 (E04) | 32.828 | 0.9602 |
| MPRNet full-frame fp16 (E06) | 32.512 | 0.9567 |

- fp16 vs fp32 (NAFNet + TLC): −0.0003 dB, tức fp16 không làm lệch số.
- **TLC cho +0.549 dB** (CI [+0.402, +0.695], 97/112 ảnh). Không TLC, NAFNet vẫn hơn Restormer full-frame +0.171 dB.
- NAFNet + TLC ≈ Restormer tile 384 (+0.043 dB, CI [−0.013, +0.099]) trên 112 ảnh. Đây là **quan sát tương quan**: TLC của NAFNet và tile nhỏ của Restormer cho gain cùng cỡ (+0.55 / +0.68 dB), gợi ý cùng một nguyên nhân (mục 6).

---

## 6. Thí nghiệm tiling lúc suy luận (P2)

Đây là thí nghiệm đổi **hyperparameter của suy luận**: kích thước cửa sổ (tile), overlap và kiểu cửa sổ cuối. Không đổi trọng số; vì vậy kết quả là *cải thiện lúc test*, không phải "model tốt hơn".

### 6.1. Quét kích thước tile (E05, 112 ảnh)

Tile chồng lấn, trộn tuyến tính trong vùng chồng, chuẩn hoá theo pixel (đã kiểm tra: với "model" là hàm đồng nhất, ảnh ghép lại giống hệt ảnh gốc).

| Cấu hình | Cửa sổ/ảnh | PSNR (dB) | Δ vs full-frame | SSIM (b) | s/ảnh | VRAM torch (GiB) |
|---|---|---|---|---|---|---|
| tile 256 / ov 32, fp32 | 24 | 33.493 | +0.665 | 0.9641 | 3.98 | 0.67 |
| **tile 384 / ov 64, fp32** | 12 | **33.504** | **+0.676** | 0.9642 | 4.75 | 1.36 |
| tile 512 / ov 64, fp32 | 6 | 33.416 | +0.588 | 0.9641 | 4.33 | 2.33 |
| tile 720 / ov 64, fp32 | 2 | 33.115 | +0.287 | 0.9618 | 3.00 | 4.48 |
| tile 720 / ov 64, fp16 | 2 | 33.115 | +0.287 | 0.9618 | 1.55 | 2.45 |
| full-frame, fp16 | 1 | 32.828 | 0 | 0.9602 | 1.40 | 4.21 |

![Hình 3. E05: PSNR và thời gian theo kích thước tile (nhãn trục bằng tiếng Anh)](../results/E05_tile_sweep.png)

- Tile càng nhỏ càng tốt, rồi bão hoà quanh 256–384 (256 vs 384: −0.011 dB, p = 0.78, không phân biệt được). Tile 384 hơn full-frame +0.676 dB (CI [+0.511, +0.842]) và tốt hơn ở 107/112 ảnh.
- **Không phải do độ chính xác số:** tile 720 fp32 và fp16 giống nhau tới 0.0005 dB.
- Tile 384 được chọn "tốt nhất" **sau khi xem kết quả trên chính 112 ảnh**, nên hơi lạc quan; E09 sửa điều này.

### 6.2. Tile 384/64 trên toàn bộ 1111 ảnh (E09)

| Cấu hình | 1111 ảnh | 999 ảnh (không dùng để chọn tile 384) | 112 ảnh |
|---|---|---|---|
| **E09 Restormer tile 384/64 fp32** | **33.641** / 0.9661 | 33.656 | 33.504 |
| E04 Restormer full-frame fp16 | 32.918 / 0.9611 | 32.928 | 32.828 |
| E03 Restormer tile 720/64 fp32 | 33.228 / 0.9633 | 33.240 | 33.115 |
| E07 NAFNet + TLC full-frame fp16 | 33.710 / 0.9668 | 33.728 | 33.547 |

| Ghép cặp d = A − B | Ảnh | trung bình [CI 95%] | A tốt hơn |
|---|---|---|---|
| E09 − E04 | 1111 | **+0.723** [+0.670, +0.776] | 1054/1111 (94.9%) |
| E09 − E04 | **999 độc lập với việc chọn tile** | **+0.728** [+0.672, +0.784] | 947/999 (94.8%) |
| E09 − E03 | 1111 | +0.413 [+0.377, +0.449] | 1045/1111 (94.1%) |
| E07 − E09 (NAFNet + TLC − Restormer tile 384) | 1111 | +0.069 [+0.042, +0.097] | 609/1111 (54.8%) |

Kết quả của E05 đứng vững trên toàn bộ test set, dương ở **11/11 sequence**, và không bị lạc quan do chọn tham số (+0.728 trên 999 ảnh không dùng để chọn). Tile 384 xoá 91% khoảng cách NAFNet − Restormer full-frame (0.723 / 0.792); phần còn lại +0.069 dB "phân biệt được nhưng rất nhỏ" (d_z = 0.15). **Chi phí:** 4.67 s/ảnh (fp32) so với 1.41 s (full-frame fp16), nhưng VRAM giảm từ 4.2 xuống 1.4 GiB (tile 384 fp16 chưa chạy, nên 3.3× lẫn cả khác biệt fp16/fp32). Số để so với paper vẫn là E04 (32.918 dB), **không phải 33.641**.

### 6.3. Cửa sổ nhỏ hay trung bình ở vùng chồng? (E08, E08b)

Hai cách giải thích đối lập: (A) cửa sổ nhỏ làm thống kê attention gần với lúc train; (B) vùng chồng lấy trung bình hai dự đoán (một dạng ensemble). Để tách: E08 đặt overlap 0; nhưng vì cửa sổ cuối được dịch lùi cho chạm biên nên vẫn còn chồng lấn (25–54% pixel ở tile 384/512). **E08b** dùng cửa sổ cuối bị cắt (`--last_window partial`) nên các tile **rời nhau hoàn toàn**, không pixel nào được trung bình.

| Tile | Tổng (E05 − full) | Cửa sổ nhỏ (rời nhau − full) | Vùng chồng (E05 − rời nhau) | Phần gain do cửa sổ nhỏ |
|---|---|---|---|---|
| 256 | +0.665 | +0.336 [+0.147, +0.524] | +0.330 | 50% |
| 384 | +0.676 | +0.465 [+0.299, +0.632] | +0.211 | 69% |
| 512 | +0.588 | +0.398 [+0.229, +0.566] | +0.191 | 68% |
| 720 | +0.287 | +0.214 [+0.101, +0.328] | +0.073 | 75% |

![Hình 4. E08: gain của tiling có/không overlap; bên phải: gain theo khoảng cách tới đường nối (tile 384)](../results/P2_E08_overlap.png)

- **Cửa sổ nhỏ chiếm 50–75% gain.** Tile rời nhau vẫn hơn full-frame +0.34 / +0.47 / +0.40 / +0.21 dB ở tile 256 / 384 / 512 / 720 (CI không chứa 0).
- **Phần "trung bình" thực chất là vá đường nối, không phải ensemble.** Sát đường nối (0–8 px) tile rời nhau *mất* 1.4–2.4 dB so với full-frame (pixel sát biên chỉ thấy ngữ cảnh phản chiếu), overlap thu hồi phần này; ở phần trong (≥ 64 px cách đường nối) tile rời nhau = tile chồng lấn (tile 384: +0.66 vs +0.56 dB).
- Gain ở phần trong **tăng đều khi tile nhỏ lại** (720: +0.20, 512: +0.53, 384: +0.66, 256: +0.83 dB); tổng gain bão hoà ở 256–384 vì số đường nối tăng.

### 6.4. Có riêng ở Restormer không? (E10)

Chạy NAFNet **không TLC** và MPRNet với tile 384/64 và 720/64 (fp16; so với full-frame của chính model; 112 ảnh):

| Model | full-frame | tile 384/64 | Δ tile 384 | tile 720/64 | Δ tile 720 |
|---|---|---|---|---|---|
| Restormer | 32.828 | 33.504 | **+0.676** [+0.511, +0.842] | 33.115 | +0.287 |
| NAFNet (không TLC) | 32.999 | 33.517 | **+0.519** [+0.372, +0.665] | 33.254 | +0.256 |
| MPRNet | 32.512 | 33.053 | **+0.541** [+0.402, +0.680] | 32.812 | +0.300 |

![Hình 5. E10: gain của tiling so với full-frame của từng model (nhãn trục bằng tiếng Anh)](../results/P2_E10_baselines.png)

- **Giả thuyết ban đầu "CNN thuần gần như không được lợi từ tiling" bị bác bỏ:** cả hai baseline được lợi cùng cỡ; Restormer chỉ nhỉnh hơn ở tile 384 (+0.158 dB so với NAFNet, CI [+0.099, +0.216]; +0.136 so với MPRNet, CI [+0.007, +0.264], sát ngưỡng); ở tile 720 không phân biệt được.
- "CNN thuần" không phải mô tả đúng: MPRNet (`CALayer`) và NAFNet (Simplified Channel Attention) đều có `AdaptiveAvgPool2d(1)`, tức thống kê toàn cục trên toàn bộ vùng đầu vào. Hiện tượng gắn với **thống kê toàn cục theo kênh**, không riêng MDTA; chưa có model "hoàn toàn cục bộ" để đối chứng.
- **NAFNet không TLC + tile 384 ≈ NAFNet + TLC** (−0.030 dB): TLC và tile sửa cùng một thứ bằng hai cách.

### 6.5. Kết luận P2

Gain của tiling lúc test (+0.72 dB trên 1111 ảnh) **chủ yếu do cửa sổ nhỏ hơn** (không do ensemble ở vùng chồng, không do precision), **không riêng Restormer**, và phù hợp với giả thuyết **lệch thống kê toàn cục theo kênh giữa patch train và ảnh test** — giả thuyết này **chưa được đo trực tiếp** (mục 8.6, 9).

---

## 7. Thí nghiệm có train: ablation với Restormer nhỏ (P3)

### 7.1. Thiết kế

P0–P2 chỉ đánh giá checkpoint có sẵn. P3 là phần đầu tiên **tự train**. Vì model đầy đủ không train được trên 8 GB, nhóm train **Restormer nhỏ** và chỉ hỏi câu hỏi *tương đối*: đổi **đúng một yếu tố** thì PSNR thay đổi bao nhiêu **so với dao động ngẫu nhiên giữa các lần train (seed)**?

| | Paper (Restormer đầy đủ) | P3 (mọi run) |
|---|---|---|
| Kiến trúc | dim 48, blocks [4,6,6,8], refinement 4 (26.1 M) | **dim 24, blocks [2,3,3,4], refinement 2** (3.813 M; 21.65 GFLOPs @256²) |
| Dữ liệu | GoPro, 16 824 patch 512×512 | **toàn bộ 16 824 patch**, crop ngẫu nhiên 128×128 + lật/xoay |
| Patch / batch | progressive 128→384, 8 GPU | **cố định 128, batch 8**, 1 GPU |
| Số iter | 300 000 (~11 triệu mẫu) | **20 000** (160 k mẫu, ≈ 9.5 epoch; ít hơn ~70×) |
| Optimizer / lr | AdamW 3·10⁻⁴; 92k iter giữ rồi cosine → 10⁻⁶ | giống; 6 000 iter giữ rồi cosine → 10⁻⁶ trong 14 000 iter (cùng tỉ lệ 30/70) |
| Loss | L1 | L1 (E12: L1 + 0.1·FFT) |
| Đánh giá | 1111 ảnh | **112 ảnh** (tập con E05), full-frame fp16 (giao thức E04/E05); luôn lấy checkpoint iter 20 000 |

Bốn run, mỗi run khác E11 **đúng một dòng cấu hình** (`diff` thật trong `docs/11_training_ablation.md`):

| Run | Thay đổi so với E11 | Giả thuyết |
|---|---|---|
| **E11** | (mốc) Restormer nhỏ, loss L1, **2 seed (100, 200)** | Độ dao động giữa 2 seed là *noise floor* |
| **E12** | loss: L1 → **L1 + 0.1·FFT** (phần thực và ảo của `rfft2`) | Blur làm mất tần số cao; loss tần số giúp khôi phục cạnh |
| **E13** | GDFN → **FFN thường** (conv1×1 → GELU → conv1×1, cùng độ rộng, bỏ cổng và depthwise conv) | GDFN đóng góp |
| **E14** | MDTA **bỏ depthwise conv 3×3 trên Q/K/V** (giữ attention theo kênh) | Phần cục bộ của MDTA đóng góp |

**Cách cài đặt không sửa Restormer** (thư mục `ext/`): basicsr tạo mọi thứ theo *tên trong YAML*, nên chỉ cần "đăng ký" tên mới. `ext/archs.py` định nghĩa `RestormerPlainFFN` và `RestormerNoDWAttn` là lớp con của `Restormer` (dựng Restormer thường rồi thay một module trong mỗi `TransformerBlock`; nhờ đó, cùng seed thì mọi tham số còn lại có đúng giá trị khởi tạo như E11); `ext/losses.py` định nghĩa `L1FFTLoss`; `scripts/train_ext.py` gọi `ext.register()` rồi chạy `basicsr.train` nguyên vẹn.

**Về loss FFT.** Làm theo "frequency reconstruction loss" của MIMO-UNet (ICCV 2021), dùng lại ở DeepRFT: L1 giữa FFT 2-D của dự đoán và ground truth, `L = L1 + 0.1·L_FFT`. Chuẩn hoá FFT dùng mặc định `backward` (không chia) như MIMO-UNet/DeepRFT, nên số hạng FFT thực tế **lớn hơn L1 khoảng 5–6×** (trung vị 5.8) dù λ = 0.1: gradient bị số hạng tần số chi phối. MPRNet và NAFNet không có loss FFT.

### 7.2. Kết quả chính (112 ảnh, full-frame fp16, iter 20 000)

Tham chiếu trên cùng 112 ảnh: ảnh mờ 25.488 dB; Restormer đầy đủ pretrained full-frame 32.828 dB.

| Run | PSNR (dB) | SSIM (b) | Params (M) | GFLOPs @256² | Δ vs trung bình E11 | Δ / seed spread | Vượt noise? | Thời gian train |
|---|---|---|---|---|---|---|---|---|
| E11 seed 100 | 27.322 | 0.8951 | 3.813 | 21.65 | −0.076 | | | 1 h 39 |
| E11 seed 200 | 27.474 | 0.8971 | 3.813 | 21.65 | +0.076 | | | 1 h 38 |
| **E12** L1 + 0.1·FFT | 27.401 | 0.8955 | 3.813 | 21.65 | **+0.002** | 0.01 | **không** | 1 h 38 |
| **E13** GDFN → FFN thường | 27.068 | 0.8890 | **3.121 (−18.1%)** | **17.13 (−20.9%)** | **−0.330** | **2.2** | **có** | 1 h 10 |
| **E14** MDTA không dwconv | 27.307 | 0.8943 | 3.763 (−1.3%) | 21.01 (−3.0%) | **−0.091** | 0.6 | **không** | 1 h 28 |

![Hình 6. P3: loss train, PSNR validation, và tác động của từng thay đổi so với noise floor (nhãn trục bằng tiếng Anh)](../results/P3_ablation.png)

**Noise floor.** Hai seed của E11 cách nhau **0.152 dB** (SSIM 0.0020). Với n = 2 chỉ có **1 bậc tự do**: s = 0.152/√2 = 0.107 dB. Sai số 1σ của hiệu "một run đơn − trung bình hai seed" là 0.131 dB, nên quy ước "**trên noise**" là |Δ| > 2 × 0.131 = **0.263 dB** (và đồng thời so với seed spread). Ngưỡng này khiêm tốn cho n = 2.

**Lưu ý quan trọng về khoảng tin cậy theo ảnh.** CI ghép cặp theo ảnh chỉ mô tả dao động *giữa các ảnh test*, **không** gồm dao động giữa các lần train. Seed 200 tốt hơn seed 100 ở 97/112 ảnh (86.6%, p = 1e-12): khác biệt giữa seed là có hệ thống cho cả model, không phải nhiễu theo ảnh. Hệ quả: E12 "có ý nghĩa" khi so với seed 100 (+0.078, CI không chứa 0) nhưng cũng "có ý nghĩa" theo chiều ngược khi so với seed 200 (−0.074); E12 nằm **giữa** hai seed. Một thí nghiệm chỉ có một seed và chỉ báo CI theo ảnh sẽ kết luận sai; vì vậy kết luận dựa trên noise floor.

### 7.3. E12 — loss FFT: không được ủng hộ

Δ = +0.002 dB, bằng 0.01 × seed spread, nằm giữa hai seed (27.322 < 27.401 < 27.474); validation giữa hai seed; ở tile 384 là +0.033. Số hạng L1 cuối train bằng E11 (0.0225 vs 0.0222), nên loss không đổi chất lượng L1 mà cũng không giúp PSNR. Vì số hạng FFT chiếm ~5–6× L1, đây không phải "FFT quá yếu" mà là **hiệu ứng ròng gần 0**. **Giới hạn:** chỉ một trọng số (0.1) và một chuẩn hoá (`backward`); cấu hình `ortho` (loss gần như L1 + chút tần số) **chưa chạy**, nên kết luận chỉ đúng cho cấu hình đã chạy. Phân tích phổ (mục 8.3) cho thấy tổng sai số không đổi, chỉ có một gợi ý rất nhỏ (2–4%) về việc dịch sai số từ dải mịn sang dải thô, chưa kết luận.

### 7.4. E13 — GDFN → FFN thường: được ủng hộ, kèm lưu ý capacity

−0.330 dB (2.2 × spread, > 0.263), **thấp hơn cả hai seed** E11; validation thấp hơn suốt quá trình train; ở tile 384 là −0.483 (2.3 × spread). Phân tích phổ: kém ở **mọi dải** (+13.8% sai số ở dải > 32 px đến +1.7% ở < 4 px). **Lưu ý:** FFN thường cũng nhỏ hơn 18.1% số tham số và 20.9% GFLOPs (đổi lại train nhanh hơn 29%), nên không tách được "cổng + dwconv" khỏi "capacity". Đây là ablation "bỏ cả hai cùng lúc" (paper tách riêng cổng và dwconv).

### 7.5. E14 — MDTA không depthwise conv: không phân biệt được với noise

−0.091 dB (0.6 × spread, < 0.263), −0.015 so với seed 100 (CI [−0.046, +0.016]); ở tile 384 là −0.129 (0.6 × spread). Mô hình giữ attention theo kênh, chỉ mất ngữ cảnh 3×3 trong q, k, v. Không bác bỏ được một hiệu ứng ≲ 0.2 dB.

### 7.6. Kiểm tra độ vững: cùng 5 checkpoint, suy luận tile 384/64 (E11c)

| Run | full-frame fp16 | tile 384/64 fp32 | tile − full | Δ vs trung bình E11 (tile) |
|---|---|---|---|---|
| E11 seed 100 | 27.322 | 27.970 | +0.648 | −0.103 |
| E11 seed 200 | 27.474 | 28.177 | +0.703 | +0.103 |
| E12 L1 + FFT | 27.401 | 28.107 | +0.706 | +0.033 |
| E13 FFN thường | 27.068 | 27.591 | +0.522 | **−0.483** |
| E14 không dwconv | 27.307 | 27.944 | +0.637 | −0.129 |

Seed spread ở tile là 0.207 dB. **Kết luận không đổi** (E12, E14 trong noise; E13 dưới cả hai seed). Thêm nữa, tile cho **+0.52 đến +0.71 dB** cho cả 5 model nhỏ train từ đầu trên patch 128: hiện tượng của P2 cũng xuất hiện ở model train từ đầu.

### 7.7. So với paper (Bảng 7 của Restormer)

Theo bản HTML của paper (ar5iv; **nhóm chưa đối chiếu với PDF**, nên xem là số tham khảo): ablation của paper là denoising Gaussian σ = 50 trên Urban100, model ~25 M, 100k iter, cho thấy bỏ dwconv khỏi MDTA giảm khoảng 0.15 dB và đổi GDFN thành FN thường giảm khoảng 0.26 dB. Hướng giống nhau: E13 −0.33 dB (cùng cỡ), E14 −0.09 dB (cùng dấu, cùng cỡ nhưng chìm trong noise). Nhiệm vụ (deblur vs denoise), quy mô (3.8 M vs 25 M), số iter (20k vs 100k) và tập đánh giá đều khác, nên chỉ nên đọc là "không mâu thuẫn".

### 7.8. Câu hỏi công bằng của P3

Các so sánh E11/E12/E13/E14 là công bằng ở các điểm: cùng dữ liệu, cùng số iter và lịch lr, cùng kích thước batch/patch, cùng seed 100 cho các biến thể (nên cùng thứ tự dữ liệu), cùng giao thức đánh giá, cùng điểm dừng (iter 20 000, không chọn checkpoint). **Không** công bằng/đáng ngờ ở: (1) E13 đổi cả capacity; (2) chỉ 1 seed cho E12–E14 và 2 seed cho E11 (noise floor chỉ 1 bậc tự do); (3) cuDNN không tất định (`cudnn.benchmark = True`) nên ngay cả cùng seed vẫn dao động; (4) 20k iter chưa hội tụ (PSNR validation còn tăng ~0.16–0.23 dB trong 4k iter cuối, phần lớn do lr giảm), nên tác động của GDFN/MDTA có thể khác ở 300k iter hoặc model đầy đủ.

---

## 8. Phân tích (P4)

P4 không chạy model mới: mọi hình và số được dựng từ PNG output và `per_image.csv`/`metrics.json` đã có (script CPU `scripts/p4_*.py`).

### 8.1. Kết quả định tính

Mỗi hình có crop 192×192 ở độ phân giải gốc (chọn theo luật "bốn output khác nhau nhiều nhất", không chọn tay) và **bản đồ sai số |output − GT| cùng một thang màu** trong từng hình; cột: ảnh mờ, GT, Restormer full-frame (E04), Restormer tile 384 (E09), MPRNet (E06), NAFNet + TLC (E07). Năm ảnh được chọn theo luật từ `per_image.csv`:

| Luật | Ảnh | Input | Restormer full | Restormer tile 384 | MPRNet | NAFNet + TLC |
|---|---|---|---|---|---|---|
| gain lớn nhất | `GOPR0881_11_01-000229` | 22.64 | 35.91 (+13.27) | 36.15 | 35.03 | 36.23 |
| điển hình | `GOPR0385_11_01-003062` | 28.07 | 35.51 (+7.44) | 36.01 | 35.21 | 35.98 |
| khó nhất | `GOPR0384_11_05-004081` | 21.58 | 27.60 | 23.12 | **21.05** | 24.30 |
| tile thua nhiều nhất | `GOPR0384_11_00-000086` | 25.84 | 34.75 | **28.51 (−6.24)** | 34.43 | 26.63 |
| tile hơn nhiều nhất | `GOPR0854_11_00-000080` | 22.46 | **25.37** | 31.60 (+6.23) | **25.50** | 32.26 |

*(PSNR cả ảnh, dB.)*

![Hình 7. Ảnh gain lớn nhất, GOPR0881_11_01-000229](../results/figures/P4_qual_best_gain.png)

Gain +13.27 dB lớn vì **đầu vào rất mờ** chứ không vì model đặc biệt tốt ở ảnh này; sai số còn lại tập trung ở cạnh mảnh (biển hiệu, cành lá). Chênh lệch giữa các model nhỏ (≤ 1.2 dB cả ảnh).

![Hình 8. Ảnh điển hình, GOPR0385_11_01-003062](../results/figures/P4_qual_typical.png)

Ba model lấy lại được các sọc graffiti trong crop nhưng còn nhoè ở chi tiết nhỏ. Khác biệt giữa các model chỉ thấy rõ khi tính số (vài phần mười dB), khó thấy bằng mắt.

![Hình 9. Ảnh khó nhất, GOPR0384_11_05-004081](../results/figures/P4_qual_hardest.png)

Cảnh đông người, mờ mạnh: ở crop, ba trong bốn output **không tốt hơn ảnh mờ** (14.6–16.5 dB so với 17.2 dB của input); đây là ảnh duy nhất MPRNet kém hơn input (21.05 < 21.58). Giả thuyết (chưa kiểm chứng): GT và ảnh mờ **lệch căn chỉnh dưới pixel/vài pixel** ở ảnh này nên không model nào đạt PSNR cao.

![Hình 10. Tile thua nhiều nhất, GOPR0384_11_00-000086](../results/figures/P4_qual_worst_tile_loss.png)

Sai khác tập trung ở **một vùng** (mặt tiền toà nhà góc trái: crop 30.23 dB full-frame, 20.58 dB tile 384, 19.47 dB NAFNet + TLC, 31.44 dB MPRNet). Hai model chỉ thấy ngữ cảnh cục bộ (tile, TLC) thua cùng kiểu, hai model có pooling toàn ảnh thì không: **phù hợp** với giả thuyết "vùng này cần ngữ cảnh toàn cục", chưa chứng minh.

![Hình 11. Tile hơn nhiều nhất, GOPR0854_11_00-000080](../results/figures/P4_qual_best_tile_gain.png)

Full-frame Restormer và MPRNet **gần như không khử mờ** ở crop (18.55 / 18.79 dB so với 18.70 dB input) trong khi tile 384 và NAFNet + TLC khôi phục chi tiết (27.64 / 27.57 dB). Minh hoạ rõ nhất cho cơ chế ở 8.6, nhưng mới là một ảnh.

### 8.2. Phân tích lỗi: 57 ảnh mà tile 384 thua full-frame (5.1%)

Phân tích thăm dò trên 1111 ảnh (đặc trưng: độ mờ input, lượng chi tiết, vùng phẳng/tối, độ không đồng nhất giữa các ô, vị trí phần sai số tăng thêm...; kiểm định **không hiệu chỉnh** cho số đặc trưng).

**"57 ảnh thua" gồm hai nhóm rất khác nhau.** Chỉ 8/57 thua hơn 1 dB; 37/57 thua ≤ 0.25 dB (cỡ nhiễu); trung vị mức thua −0.13 dB. Theo số lượng, 29/57 nằm ở `GOPR0396_11_00` (một sequence mà tile chỉ hơn +0.08 dB trung bình, thua tối đa −0.75 dB); theo mức độ, các ca thua lớn (−6.24, −5.25, −4.48 dB) nằm ở `GOPR0384`.

- **Nguyên nhân chung rõ nhất: ảnh thua là ảnh gần như không mờ**, nên không có gì để sửa. Trung vị tỉ số gradient input/GT (`blur_ratio`, 1 = input sắc như GT) là 0.83 ở nhóm thua so với 0.57 ở nhóm còn lại (AUC 0.87); gain của tile **giảm đơn điệu theo độ nhẹ của mờ**:

| `blur_ratio` | < 0.45 | 0.45–0.55 | 0.55–0.65 | 0.65–0.75 | 0.75–0.85 | > 0.85 |
|---|---|---|---|---|---|---|
| số ảnh | 172 | 323 | 274 | 192 | 123 | 27 |
| gain trung bình của tile (dB) | +1.02 | +1.00 | +0.76 | +0.44 | +0.13 | **−0.14** |
| % ảnh tile thua | 1% | 1% | 3% | 3% | 13% | **85%** |

  Diễn giải (giả thuyết): khi ảnh gần sắc, lợi ích "đưa thống kê về cỡ lúc train" không còn đáng kể, còn cái giá cố định của tile (biên cửa sổ chỉ thấy ngữ cảnh phản chiếu, mất ngữ cảnh ngoài cửa sổ) thì còn.
- **Các ca thua lớn (8 ảnh > 1 dB) là sai số cấu trúc trong một cửa sổ**, không phải ở đường nối: trung vị 64% sai số tăng thêm nằm trong **một** ô trong 8 ô (nếu phân bố đều thì mỗi ô 12.5%), và chỉ 24% nằm trong dải ±16 px quanh biên cửa sổ (dải này chiếm 28% diện tích). **Không có dấu hiệu lệch màu/độ sáng toàn cục** (thành phần tần số thấp ~1.1% MSE ở cả hai cách suy luận; lệch trung bình theo kênh ~0.0004 trên thang 0–1).
- **Model chỉ nhìn cục bộ thua cùng ảnh:** trong 8 ảnh thua nhiều nhất, NAFNet + TLC thấp hơn Restormer full-frame ở 6/8, MPRNet full-frame cao hơn Restormer tile 384 ở 7/8. Trên 112 ảnh, gain theo ảnh của tile tương quan mạnh giữa các model (Spearman 0.90 Restormer–NAFNet không TLC, 0.80 Restormer–MPRNet): ảnh nào được lợi/hại từ cửa sổ nhỏ là **tính chất của ảnh**.

![Hình 12. Thống kê lỗi tile: (a) tỉ lệ thua theo sequence, (b) phân bố gain, (c, d) theo độ mờ input, (e) gain theo vùng ảnh, (f) vị trí phần sai số tăng thêm](../results/figures/P4_tile_failure_stats.png)

![Hình 13. Bản đồ sai số tile − full-frame cho 4 ảnh thua nhiều nhất (đỏ: tile tệ hơn); đường chấm trắng là biên các cửa sổ 384](../results/figures/P4_tile_loss_maps.png)

Vùng thua kết thúc **đúng ở biên cửa sổ**: một cửa sổ cụ thể cho kết quả xấu, chứ không phải toàn ảnh. Nguyên nhân "cảnh cần ngữ cảnh toàn cục hơn thống kê cục bộ" là **giả thuyết**, không có thí nghiệm can thiệp.

### 8.3. Phân tích tần số

Trên luma, sai số (output − GT) được tách theo 5 dải bước sóng (Parseval, tổng 5 dải = MSE). MSE luma × 10⁴ trên 112 ảnh:

| Model | > 32 px | 16–32 | 8–16 | 4–8 | < 4 px | Tổng | PSNR gộp |
|---|---|---|---|---|---|---|---|
| ảnh mờ gốc | 4.716 | 8.411 | 11.805 | 8.440 | 1.995 | 35.37 | 24.51 |
| Restormer full-frame | 0.446 | 0.642 | 1.470 | 2.201 | 1.282 | 6.04 | 32.19 |
| Restormer tile 384 | 0.398 | 0.596 | 1.283 | 1.800 | 1.189 | 5.27 | 32.79 |
| MPRNet | 0.537 | 0.882 | 1.850 | 2.388 | 1.305 | 6.96 | 31.57 |
| NAFNet + TLC | 0.362 | 0.535 | 1.198 | 1.818 | 1.230 | 5.14 | 32.89 |
| E11 seed 100 | 2.039 | 3.801 | 7.266 | 7.056 | 1.941 | 22.10 | 26.56 |
| E11 seed 200 | 1.964 | 3.635 | 7.075 | 6.839 | 1.927 | 21.44 | 26.69 |
| E12 (L1 + FFT) | 2.054 | 3.826 | 7.144 | 6.801 | 1.900 | 21.73 | 26.63 |
| E13 (FFN thường) | 2.278 | 4.164 | 7.922 | 7.328 | 1.966 | 23.66 | 26.26 |
| E14 (MDTA không dwconv) | 2.066 | 3.823 | 7.411 | 7.031 | 1.950 | 22.28 | 26.52 |

*(PSNR gộp tính từ MSE gộp trên các ảnh, bị chi phối bởi ảnh khó, nên khác PSNR trung bình theo ảnh ở các bảng chính.)*

![Hình 14. Phổ tần số: tỉ lệ công suất output/GT, sai số còn lại, tác động của tile và của E12/E13/E14 (nhãn trục bằng tiếng Anh)](../results/figures/P4_spectrum.png)

- **Tile không thêm chi tiết tần số cao nhưng giảm sai số ở mọi dải:** tỉ lệ công suất output/GT gần như không đổi (0.836 vs 0.844 ở f ∈ [0.1, 0.25); 0.418 vs 0.421 ở f ≥ 0.25), nhưng MSE theo dải giảm ở cả 5 dải (Restormer, 112 ảnh): −10.8% (> 32 px), −7.1%, −12.7%, **−18.2% (4–8 px)**, −7.3% (< 4 px); tổng −12.8%. Dải > 32 px (màu, độ sáng) chỉ chiếm 7% MSE nên không giải thích được 12.8%: **không ủng hộ** cách giải thích "tile sửa lệch màu/độ sáng". Trên 1111 ảnh, tổng MSE gộp của Restormer giảm 17.9% (5.82 → 4.78).
- **Loss FFT (E12) không phân biệt được với noise seed ở sai số tần số cao:** tổng sai số của E12 = 0.998 × trung bình E11; từng dải lệch −2.1% đến +2.9%, cùng cỡ chênh giữa hai seed (0.8–4.4%). Một gợi ý nhỏ, chưa kết luận: E12 hơi thấp hơn ở hai dải mịn và hơi cao hơn ở hai dải thô; vì chỉ có 1 run E12 và 2 seed E11 nên đây không phải bằng chứng.
- Mọi model đều mất phần lớn năng lượng GT ở tần số cao (output/GT ≈ 0.25 ở Nyquist cho model lớn): một phần là nhiễu/nén ở GT mà model train bằng L1/MSE không thể dự đoán.

### 8.4. Accuracy–complexity

PSNR so với số tham số, GFLOPs @256×256 và thời gian/ảnh. **Hai tập ảnh không bao giờ trộn trên cùng một trục** (1111 ảnh ở hàng trên, 112 ảnh ở hàng dưới của Hình 15).

**1111 ảnh:**

| Model | Suy luận | Precision | PSNR (dB) | Params (M) | GFLOPs @256² | GFLOPs/ảnh (ước lượng) | s/ảnh |
|---|---|---|---|---|---|---|---|
| Restormer | full-frame | fp16 | 32.918 | 26.13 | 154.88 | 2178 | 1.41 |
| Restormer | tile 720/64 | fp32 | 33.228 | 26.13 | 154.88 | 2450 | 2.99 † |
| Restormer | tile 384/64 | fp32 | 33.641 | 26.13 | 154.88 | 4182 | 4.67 |
| MPRNet | full-frame | fp16 | 32.658 | 20.13 | 759.41 | 10679 | 1.87 |
| NAFNet + TLC | full-frame | fp16 | **33.710** | 67.89 | **63.05** | **887** | **0.66** |

† E03 dùng thời gian cả process (gồm khởi động). GFLOPs/ảnh là số **suy ra** = GFLOPs@256² × số pixel được xử lý / 256².

![Hình 15. PSNR theo tham số, GFLOPs và giây/ảnh (nhãn bằng tiếng Anh; hàng 1: 1111 ảnh; hàng 2: 112 ảnh; hàng 3: model nhỏ P3, trục y riêng)](../results/figures/P4_accuracy_complexity.png)

- **NAFNet + TLC nằm trên biên Pareto ở cả ba trục trừ số tham số:** PSNR cao nhất, ít GFLOPs nhất, nhanh nhất, nhưng nhiều tham số nhất (67.9 M = 2.6× Restormer). Số tham số không dự đoán được tốc độ/FLOPs: MPRNet ít tham số nhất nhưng nhiều FLOPs nhất (4.9× Restormer) và chậm nhất.
- **Tile 384 đổi thời gian lấy PSNR:** Restormer 1111 ảnh +0.723 dB (32.918 → 33.641) với 3.3× thời gian (lẫn khác biệt fp16/fp32) và 1.9× FLOPs/ảnh ước lượng, nhưng VRAM giảm (4.2 → 1.4 GiB).
- **Cùng PSNR, khác chi phí (112 ảnh):** NAFNet không TLC tile 384 (33.517 dB, 0.75 s fp16) ≈ Restormer tile 384 (33.504 dB, 4.75 s fp32). Không nên đọc thành "NAFNet nhanh hơn 6.3×" vì precision khác nhau.
- **Model nhỏ P3 (3.8 M):** 27.32–27.47 dB (full-frame) trên 112 ảnh, thấp hơn Restormer đầy đủ (32.83 dB) khoảng **5.4–5.5 dB** với số tham số / GFLOPs ít hơn 6.9× / 7.2× và nhanh hơn 3.6×. **Không so được độ chính xác tuyệt đối:** model nhỏ chỉ train 20k iter (~1/70 số mẫu), còn Restormer là checkpoint 300k iter với progressive learning; chỉ dùng để so các biến thể P3 với nhau.

### 8.5. Ưu và nhược điểm của Restormer (rút từ kết quả của nhóm)

**Ưu điểm.**

- Attention **toàn cục mà tuyến tính theo độ phân giải** (ma trận C×C, 48×48 ở mỗi head), nên chạy được full-frame 1280×720 ở fp16 trong 4.2 GiB và không cần chia cửa sổ để *tồn tại*.
- **Chất lượng cạnh tranh** với số tham số vừa phải (26.1 M): hơn MPRNet +0.26 dB (81.8% ảnh) với ít FLOPs hơn 4.9×.
- **GDFN có đóng góp đo được** trong thí nghiệm train (−0.33 dB khi bỏ, vượt noise).
- Một kiến trúc dùng chung cho nhiều tác vụ (13 checkpoint cho deblur, denoise, deraining, defocus; ta đã dùng motion deblurring và Gaussian color denoising, mục 9).

**Nhược điểm.**

- **Không phải model tốt nhất trên GoPro ở giao thức chuẩn:** NAFNet + TLC hơn +0.79 dB với 2.5× ít FLOPs; ngay cả sau tile 384 vẫn kém 0.069 dB.
- **Nhạy với kích thước vùng suy luận** (full-frame kém tile 384 0.72 dB): cùng một checkpoint cho điểm khác nhau tuỳ cách suy luận, nên "một con số PSNR" cần ghi rõ giao thức. Đây là hệ quả của việc train trên patch nhỏ và test trên ảnh lớn; hiện tượng cũng có ở MPRNet, NAFNet.
- **Nặng và đòi hỏi tài nguyên để train** (model đầy đủ không train được batch lớn trên 8 GB; paper dùng 8 GPU và lịch progressive). Chậm hơn NAFNet 2.1×.
- **Ảnh gần sắc và cảnh phức tạp:** tile giảm hiệu quả/thất bại cục bộ; bản thân model vẫn thất bại trên ảnh mà GT lệch căn chỉnh.
- Loss chỉ L1: mất chi tiết tần số cao nhất (output/GT ≈ 0.25 ở Nyquist), điển hình của model tối ưu PSNR.

### 8.6. Giải thích hiện tượng tile: đã đo và giả thuyết

**Hiện tượng:** cùng trọng số, đổi suy luận từ full-frame sang tile 384/64 làm PSNR tăng +0.723 dB (E09, 1111 ảnh).

**Đã đo trực tiếp (12 quan sát):**

| # | Quan sát | Bằng chứng |
|---|---|---|
| 1 | Gain có thật, hệ thống, không do precision (94.9% ảnh; 11/11 sequence; +0.728 trên 999 ảnh độc lập) | E09, E05 |
| 2 | Cửa sổ nhỏ hơn thì tốt hơn rồi bão hoà (full 32.83 → 720: 33.12 → 512: 33.42 → 384: 33.50 ≈ 256: 33.49) | E05 |
| 3 | Cửa sổ nhỏ chiếm 50–75% gain (tile rời nhau vẫn +0.21 đến +0.47 dB) | E08b |
| 4 | Vùng chồng chủ yếu vá thiệt hại ở đường nối, không phải ensemble | E08b, phân tích theo khoảng cách |
| 5 | Gain phần trong cửa sổ tăng đều khi tile nhỏ lại (+0.20 → +0.83 dB) | E08b |
| 6 | Không riêng Restormer (NAFNet +0.52, MPRNet +0.54 ở tile 384) | E10 |
| 7 | TLC ≈ tile 384 (−0.030 dB) | E07c, E10 |
| 8 | Có cả ở model nhỏ train từ đầu trên patch 128 (+0.52 đến +0.71 dB) | E11c |
| 9 | Gain phụ thuộc mức mờ (+1.0 dB mờ nặng → −0.14 dB gần sắc) | P4 |
| 10 | Ảnh nào được lợi là tính chất của ảnh, chung giữa các model (Spearman 0.80–0.90) | P4 |
| 11 | Tile giảm sai số ở mọi dải, nhiều nhất 4–8 px, gần như không đổi phổ công suất; không phải lệch màu/độ sáng | P4 |
| 12 | Tile thua ở 5.1% ảnh, chủ yếu ảnh gần sắc; thua lớn là sai số cấu trúc trong một cửa sổ | P4 |

**Cơ chế đề xuất — vẫn là GIẢ THUYẾT, chưa chứng minh trực tiếp:** các model có phép gom thống kê toàn cục theo kênh (MDTA, pooling toàn cục trong channel attention) được train trên patch nhỏ (Restormer 128–384, NAFNet/MPRNet 256), nhưng test full-frame 1280×720 lấy thống kê trên vùng lớn gấp 6 (patch 384) đến 56 (patch 128) lần, nên **lệch phân phối so với lúc train**. Cửa sổ nhỏ đưa thống kê về cỡ lúc train; TLC làm đúng việc đó cho NAFNet. Cái giá của cửa sổ nhỏ là mất ngữ cảnh ngoài cửa sổ và biên chỉ thấy ngữ cảnh phản chiếu, nên ở ảnh gần sắc hoặc cảnh phức tạp tile có thể thua.

**Chưa kiểm chứng (thí nghiệm đề xuất, không chạy):** (i) đo trực tiếp độ lệch thống kê kênh (đầu ra pooling, ma trận attention) giữa patch train và ảnh đầy đủ; (ii) model không có phép toàn cục nào để làm đối chứng; (iii) tile nhỏ hơn (128–192) hoặc TLC cho Restormer (tính thống kê MDTA trên cửa sổ nhưng suy luận full-frame); (iv) vì sao Restormer hơi nhạy hơn (+0.14–0.16 dB ở tile 384); (v) giả thuyết lệch căn chỉnh GT ở ảnh khó nhất.

---

## 9. Khử nhiễu Gaussian màu (P5)

Chi tiết, lệnh chạy và nguồn dữ liệu: `docs/13_denoising.md`; số liệu: `results/P5_denoising.md|csv`, `results/P5_paired_tests.csv`.

### 9.1. Thiết lập

- **Bài toán:** ảnh sạch cộng nhiễu Gaussian i.i.d. σ ∈ {15, 25, 50} (thang 0–255), khôi phục ảnh RGB. Metric: PSNR trên RGB như script đánh giá chính thức (SSIM skimage để tham khảo; paper chỉ báo PSNR).
- **Dữ liệu test:** CBSD68 (68 ảnh), Kodak24 (24 ảnh, bản gốc 768×512), McMaster (18 ảnh), Urban100 (100 ảnh, độ phân giải gốc). Nhiễu sinh với seed cố định 0 như script test của Restormer, nên mọi model thấy **cùng một ảnh nhiễu**.
- **Model:** Restormer **blind** (một checkpoint cho mọi σ, không biết σ, E16) và **non-blind** (một checkpoint cho mỗi σ, E16b), đều là checkpoint công bố. Baseline: **DRUNet** (Zhang et al., TPAMI 2021) từ repo DPIR, checkpoint `drunet_color.pth`, nhận thêm bản đồ mức nhiễu (ta cho đúng σ thật, tức là có lợi cho DRUNet), suy luận theo giao thức chính thức của DPIR (chia 4 góc phần tư), E17.
- **Kiểm tra giao thức:** chạy nguyên văn script test + evaluate của Restormer (E16d) cho **440/440 ảnh giống hệt từng pixel** với wrapper của nhóm. Hai bẫy dữ liệu bị phát hiện nhờ đối chiếu số công bố: Kodak24 bản crop 500×500 của repo FFDNet làm cả hai model thấp ~0.12–0.15 dB (E18, E18b), và một mirror Urban100 trên Hugging Face bị thu nhỏ một nửa (đã loại).

### 9.2. Kết quả (PSNR dB; số công bố trong ngoặc là Bảng 5 của paper Restormer)

| Bộ | σ | DRUNet (E17) | Restormer blind (E16) | Restormer non-blind (E16b) | Blind − DRUNet, của ta (công bố) |
|---|---|---|---|---|---|
| CBSD68 | 15 / 25 / 50 | 34.30 / 31.69 / 28.51 | **34.39 / 31.78 / 28.59** | 34.40 / 31.79 / 28.60 | +0.08 / +0.08 / +0.09 (+0.09 / +0.09 / +0.08) |
| Kodak24 | 15 / 25 / 50 | 35.31 / 32.89 / 29.87 | **35.44 / 33.02 / 30.00** | 35.47 / 33.04 / 30.01 | +0.13 / +0.13 / +0.13 (+0.13 / +0.13 / +0.14) |
| McMaster | 15 / 25 / 50 | 35.41 / 33.15 / 30.08 | **35.55 / 33.31 / 30.29** | 35.61 / 33.34 / 30.30 | +0.15 / +0.17 / +0.20 (+0.15 / +0.17 / +0.21) |
| Urban100 | 15 / 25 / 50 | 34.83 / 32.61 / 29.61 | **35.06 / 32.91 / 30.02** | 35.13 / 32.96 / 30.02 | +0.23 / +0.30 / +0.40 (+0.25 / +0.31 / +0.41) |

- **Tái lập:** Restormer blind và non-blind lệch số công bố tối đa 0.005 dB (làm tròn) ở 12/12 ô; DRUNet lệch tối đa 0.017 dB (Urban100 σ = 15).
- **Kiểm định ghép cặp** (PSNR từng ảnh, cùng nhiễu): Restormer blind hơn DRUNet ở **626/630** cặp ảnh–σ; CI 95% của mọi ô đều > 0, p ≤ 1.3e-6.
- **Blind vs non-blind:** non-blind chỉ hơn +0.004 … +0.079 dB; một checkpoint blind là đủ.

![Hình: khử nhiễu σ = 50, DRUNet vs Restormer](../results/figures/P5_qualitative_sigma50.png)

*Hình 9.1. σ = 50, hai ảnh chọn theo luật cố định (chênh Restormer − DRUNet bằng trung vị của bộ): Urban100 `img_075` (+0.36 dB) và Kodak24 `kodim11` (+0.11 dB); crop là cửa sổ hai output khác nhau nhiều nhất. Cả hai model khôi phục được hoạ tiết lặp đều nhưng đều mất chi tiết nhỏ đã chìm trong nhiễu; khác biệt giữa hai model nhỏ hơn nhiều so với khác biệt với ảnh gốc. Đây là minh hoạ, bằng chứng là bảng ghép cặp.*

### 9.3. Độ phức tạp (RTX 4060 Laptop 8 GB, một ảnh một lần, chỉ tính forward)

| Model | Params (M) | GFLOPs @256² | s/ảnh CBSD68 / McMaster / Kodak24 | VRAM đỉnh (GiB) CBSD68 / Kodak24 |
|---|---|---|---|---|
| DRUNet, fp32 | 32.64 | 138.8 | **0.076 / 0.108 / 0.250** | **0.21 / 0.35** |
| Restormer blind, fp32 | **26.11** | 154.9 | 0.388 / 0.622 / 0.976 | 1.46 / 3.43 |
| Restormer blind, fp16 (E16c) | 26.11 | 154.9 | 0.181 / 0.300 / 0.464 | 0.81 / 1.84 |

Restormer **ít tham số hơn 20%**, FLOPs nhiều hơn 12%, nhưng **chậm hơn 3.9–5.8×** và **tốn VRAM hơn 7–10×** ở fp32. Urban100 (tới ~1.2 Mpixel) không vừa 8 GB ở fp32 với Restormer: 51/100 ảnh phải chạy fp16; E16c (fp16 toàn bộ) lệch fp32 ≤ 0.0025 dB mỗi ảnh nên không đổi con số nào. Như ở P1, FLOPs không dự đoán được thời gian: MDTA có nhiều phép chuyển vị/chuẩn hoá trên feature map độ phân giải đầy đủ (bị giới hạn bởi băng thông bộ nhớ), còn DRUNet là chuỗi conv 3×3 rất hợp cuDNN.

### 9.4. Phân tích

1. **Lợi thế nhất quán nhưng khiêm tốn, phụ thuộc loại ảnh.** Nhỏ nhất ở CBSD68 (ảnh nhỏ 481×321, kết cấu tự nhiên, +0.08 dB, không đổi theo σ), lớn nhất ở Urban100 (ảnh kiến trúc độ phân giải cao, nhiều đường thẳng và hoạ tiết lặp, +0.23 → +0.40 dB, tăng theo σ). **Giả thuyết** (chưa kiểm chứng bằng ablation của nhóm): attention toàn cục theo kênh của MDTA khai thác được cấu trúc lặp ở xa và ngữ cảnh rộng, càng có ích khi nhiễu mạnh; DRUNet là CNN với vùng nhìn cục bộ hơn. Bảng 7 của paper (ablation trên Urban100) cho cùng chiều.
2. **Cái giá là thời gian và bộ nhớ, không phải tham số:** +0.08 … +0.40 dB đổi lấy ~4–6× thời gian và ~7–10× VRAM. Với ảnh nhỏ, +0.08 dB (CBSD68) khó có ý nghĩa thực tế.
3. **So sánh công bằng về thông tin:** Restormer blind không biết σ vẫn hơn DRUNet được cho σ đúng.
4. **Đối chiếu với deblurring:** ở GoPro, CNN NAFNet (2022) hơn Restormer 0.79 dB; ở denoising Gaussian, Restormer hơn CNN DRUNet (2020). Hai baseline khác thế hệ và NAFNet không có checkpoint Gaussian màu, nên P5 **không** cho phép kết luận "Transformer tốt hơn CNN"; lợi thế kiến trúc phụ thuộc nhiệm vụ và đối thủ.
5. **Giao thức có thể quan trọng ngang khác biệt giữa model:** chạy DRUNet cả ảnh với replicate-pad (E17b) kém giao thức chính thức 0.06–0.33 dB trung bình (một ảnh tới −2.04 dB), gấp 1–4 lần khoảng cách Restormer − DRUNet ở CBSD68; bản Kodak24 bị crop lệch 0.12–0.15 dB. Vì vậy nhóm kiểm tra bộ dữ liệu và giao thức bằng số công bố trước khi so sánh.

---

## 10. Giới hạn

1. **Không train đầy đủ.** Model 26.1 M chỉ vừa batch 2×128 ở fp32 trên 8 GB, không chạy được progressive learning (patch tới 384), nên ước tính train đầy đủ cỡ hàng tháng. Mọi số của model đầy đủ là **checkpoint công bố**, không phải do nhóm train.
2. **Model nhỏ, ngân sách train rất ngắn.** 3.8 M tham số, 20k iter × batch 8 (≈ 9.5 epoch, ~1/70 số mẫu của paper), chưa hội tụ; kết quả chỉ đáng tin để so các biến thể *với nhau*, không để suy ra tác động ở model đầy đủ. Thấp hơn Restormer đầy đủ ~5.4 dB.
3. **Thống kê mẫu nhỏ.** E11 có 2 seed (noise floor 1 bậc tự do, s = 0.107 dB); E12–E14 chỉ 1 seed; delta nhỏ hơn ~0.26 dB **không phát hiện được** (không có nghĩa hiệu ứng bằng 0). Các thí nghiệm tile/baseline/ablation chạy trên 112 ảnh, CI rộng hơn (±0.15–0.2 dB cho "so với full-frame"). p-value hai phía, không hiệu chỉnh nhiều phép so; các kết luận sát ngưỡng (p = 0.038, 0.046) được đọc là "xấp xỉ". Mỗi model chỉ một checkpoint.
4. **Tập con 112 ảnh khác tập 1111 ảnh** (~0.1 dB), và phần phân tích lỗi trên 1111 ảnh có các ảnh liền khung trong 11 sequence nên không độc lập.
5. **GPU laptop dùng chung.** Thời gian/ảnh không kiểm soát nhiệt độ/xung nhịp, các attempt chạy khác ngày và khác precision; chỉ đọc ở mức độ lớn (sai số ~1.3×). Tile 384 chưa chạy ở fp16.
6. **Giao thức không giống tuyệt đối paper:** fp16 autocast (fp32 full-frame OOM), không có MATLAB nên SSIM (b) là xấp xỉ; FLOPs Restormer đo 154.9 so với ≈ 140 trong paper.
7. **Cơ chế của hiện tượng tile là giả thuyết**, chưa đo trực tiếp (mục 8.6). Các giải thích cho ảnh khó (lệch căn chỉnh GT) chưa kiểm chứng.
8. **Ablation có yếu tố gây nhiễu:** E13 đổi cả capacity (−18.1% tham số); E12 chỉ một trọng số và một chuẩn hoá FFT (`ortho` chưa chạy); E14 chỉ bỏ dwconv chứ không bỏ attention.
9. **Denoising chỉ ở mức đánh giá (mục 9).** Chỉ nhiễu Gaussian màu σ = 15/25/50, một lần lấy mẫu nhiễu (seed 0, không đo phương sai theo nhiễu); không có ảnh xám, nhiễu thật (SIDD), train hay ablation cho denoising; chỉ một baseline (DRUNet). Script non-blind gốc của Restormer không chạy được với nhiều σ một lúc (tên YAML ghép từ cả chuỗi σ), nên chạy từng σ. Dữ liệu lấy từ mirror (link Drive gốc lỗi), đã kiểm chứng bằng số công bố và SHA-256.
10. **Một số bước không qua `run.sh`** (đã ghi trong từng `docs/NN_*.md`): thử nhanh vài ảnh trước khi chạy, script phân tích CPU P4, các tính toán `summarize_*.py`. Mọi suy luận GPU tạo ra số trong bảng đều là attempt `valid=yes` trong `results/experiments.csv`.
11. **Số tham chiếu từ paper:** số của paper Restormer (Bảng 7, GFLOPs ≈ 140) lấy từ bản HTML/ghi chú và nhóm chưa đối chiếu với PDF; số của MPRNet/NAFNet lấy từ README của họ, có đối chiếu bằng chạy lại (≤ 0.02 dB).

---

## 11. Kết luận

- **Tái lập:** với checkpoint công bố, giao thức full-frame fp16 cho **32.918 dB / 0.9611**, khớp paper (32.92 / 0.961); MPRNet và NAFNet cũng khớp số công bố trong ≤ 0.02 dB. Cùng giao thức: **NAFNet + TLC 33.710 > Restormer 32.918 > MPRNet 32.658 dB**. Trên GoPro, Restormer vượt MPRNet nhưng không vượt NAFNet; Transformer không quyết định kết quả ở bài toán này.
- **Hyperparameter suy luận:** tile 384/64 cho +0.72 dB so với full-frame trên 1111 ảnh (94.9% ảnh, 11/11 sequence). Gain chủ yếu do cửa sổ nhỏ hơn, không do ensemble hay precision, và không riêng Restormer (MPRNet, NAFNet cũng được +0.5 dB). Đây là cải thiện lúc suy luận, **không phải model tốt hơn paper**.
- **Ablation có train:** với Restormer nhỏ 20k iter, noise floor giữa hai seed là 0.15 dB. **GDFN → FFN thường mất 0.33 dB** (vượt noise; lẫn capacity); loss FFT (+0.00) và bỏ dwconv của MDTA (−0.09) không phân biệt được với noise.
- **Khử nhiễu Gaussian màu:** checkpoint Restormer blind/non-blind khớp Bảng 5 của paper trong ±0.005 dB trên 4 bộ × 3 mức nhiễu; Restormer hơn DRUNet +0.08 … +0.40 dB (626/630 cặp ảnh–σ), lớn nhất ở Urban100 và ở nhiễu mạnh, với giá ~4–6× thời gian và ~7–10× VRAM. Kết hợp với P1: Restormer mạnh ở denoising so với DRUNet nhưng thua NAFNet ở deblurring; kiến trúc Transformer không tự động thắng.
- **Phân tích:** tile thua ở 5.1% ảnh, chủ yếu ảnh gần sắc; lỗi lớn là sai số cấu trúc trong một cửa sổ; tile giảm sai số ở mọi dải bước sóng; NAFNet + TLC là điểm tốt nhất trên trục chất lượng – FLOPs – thời gian, Restormer tile 384 đổi 3.3× thời gian lấy +0.72 dB.
- **Hướng tiếp theo** (chưa làm): (a) đo trực tiếp thống kê toàn cục theo kênh ở train vs test, và thử TLC cho Restormer; (b) seed thứ ba cho E11 và seed thứ hai cho E12–E14 để siết noise floor; (c) E12 với `norm='ortho'`; (d) độ nhạy với learning rate; (e) denoising: nhiều seed nhiễu, nhiễu thật (SIDD), baseline mới hơn DRUNet.

---

## 12. Tài liệu tham khảo

1. S. W. Zamir, A. Arora, S. Khan, M. Hayat, F. S. Khan, M.-H. Yang. *Restormer: Efficient Transformer for High-Resolution Image Restoration.* CVPR 2022. arXiv:2111.09881. Mã: https://github.com/swz30/Restormer
2. S. W. Zamir, A. Arora, S. Khan, M. Hayat, F. S. Khan, M.-H. Yang, L. Shao. *Multi-Stage Progressive Image Restoration* (MPRNet). CVPR 2021. arXiv:2102.02808. Mã: https://github.com/swz30/MPRNet
3. L. Chen, X. Chu, X. Zhang, J. Sun. *Simple Baselines for Image Restoration* (NAFNet). ECCV 2022. arXiv:2204.04676. Mã: https://github.com/megvii-research/NAFNet
4. X. Chu, L. Chen, C. Chen, X. Lu. *Improving Image Restoration by Revisiting Global Information Aggregation* (TLC). ECCV 2022. arXiv:2112.04491.
5. S. Nah, T. H. Kim, K. M. Lee. *Deep Multi-scale Convolutional Neural Network for Dynamic Scene Deblurring* (GoPro). CVPR 2017. arXiv:1612.02177.
6. S.-J. Cho, S.-W. Ji, J.-P. Hong, S.-W. Jung, S.-J. Ko. *Rethinking Coarse-to-Fine Approach in Single Image Deblurring* (MIMO-UNet). ICCV 2021. arXiv:2108.05054.
7. X. Mao, Y. Liu, F. Liu, Q. Li, W. Shen, Y. Wang. *Intriguing Findings of Frequency Selection for Image Deblurring* (DeepRFT). AAAI 2023.
8. J. Liang, J. Cao, G. Sun, K. Zhang, L. Van Gool, R. Timofte. *SwinIR: Image Restoration Using Swin Transformer.* ICCV Workshops 2021.
9. Z. Wang, X. Cun, J. Bao, W. Zhou, J. Liu, H. Li. *Uformer: A General U-Shaped Transformer for Image Restoration.* CVPR 2022.
10. A. Dosovitskiy et al. *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale* (ViT). ICLR 2021.
11. A. El-Nouby et al. *XCiT: Cross-Covariance Image Transformers.* NeurIPS 2021.
12. I. Loshchilov, F. Hutter. *Decoupled Weight Decay Regularization* (AdamW). ICLR 2019.
13. Z. Wang, A. C. Bovik, H. R. Sheikh, E. P. Simoncelli. *Image Quality Assessment: From Error Visibility to Structural Similarity.* IEEE TIP 2004.
14. K. Zhang, Y. Li, W. Zuo, L. Zhang, L. Van Gool, R. Timofte. *Plug-and-Play Image Restoration with Deep Denoiser Prior* (DRUNet/DPIR). IEEE TPAMI 2021. Mã: https://github.com/cszn/DPIR
15. D. Martin, C. Fowlkes, D. Tal, J. Malik. *A Database of Human Segmented Natural Images…* (BSD; CBSD68). ICCV 2001.
16. L. Zhang, X. Wu, A. Buades, X. Li. *Color Demosaicking by Local Directional Interpolation and Nonlocal Adaptive Thresholding* (McMaster). J. Electronic Imaging 2011.
17. J.-B. Huang, A. Singh, N. Ahuja. *Single Image Super-Resolution from Transformed Self-Exemplars* (Urban100). CVPR 2015.
18. Tài liệu nội bộ của dự án: `docs/00`–`docs/13`, `docs/PLAN.md`, `results/`, `runs/*/notes.md`.

---

## Phụ lục A. Ký hiệu và quy ước đọc bảng

- **PSNR**: dB, trung bình theo ảnh; **SSIM (b)** = `basicsr` 3D (≈ MATLAB, để so với paper); **SSIM (a)** = `skimage` 2D theo kênh (tham khảo).
- **full-frame**: một lần forward cho cả khung 1280×720 (pad bội số 8); **tile T/O**: cửa sổ T×T, overlap O px, trộn tuyến tính trong vùng chồng.
- **TLC**: Test-time Local Converter của NAFNet. **E-số**: mã experiment trong `runs/` (Phụ lục B). **fp16**: `torch.autocast(float16)`, trọng số fp32.
- **Δ ghép cặp**: hiệu PSNR từng ảnh, kèm CI 95%; **seed spread**: hiệu giữa hai seed E11 (0.152 dB full-frame, 0.207 dB tile).
- Dấu chấm là dấu thập phân trong toàn báo cáo.

## Phụ lục B. Danh sách experiment

| ID | Nội dung | Dữ liệu | Kết quả chính | Tài liệu |
|---|---|---|---|---|
| E01 | Benchmark tốc độ/VRAM | tensor ngẫu nhiên | model đầy đủ chỉ vừa batch 2×128 | `docs/04` |
| E02 | Smoke train model đầy đủ 3k iter | sub2k / sub100 | +0.15 dB so với identity (pipeline OK) | `docs/05` |
| E03 | Restormer pretrained, tile 720/64 fp32 | 1111 | 33.228 dB / 0.9633 | `docs/07` |
| E04 | Restormer pretrained, full-frame fp16 | 1111 | **32.918 dB / 0.9611 (khớp paper)** | `docs/08` |
| E05 | Quét tile 256–720, fp16/fp32 | 112 | tile 384: +0.676 dB | `docs/08` |
| E06 | MPRNet, full-frame fp16 | 1111 | 32.658 dB / 0.9589 | `docs/09` |
| E07 | NAFNet-w64 + TLC, full-frame fp16 | 1111 | 33.710 dB / 0.9668 | `docs/09` |
| E07b | Params + GFLOPs @256² | — | 26.13 / 20.13 / 67.89 M; 154.9 / 759.4 / 63.0 G | `docs/09` |
| E07c | NAFNet không TLC | 112 | TLC đóng góp +0.549 dB | `docs/09` |
| E07d | NAFNet + TLC ở fp32 | 112 | fp16 vs fp32: −0.0003 dB | `docs/09` |
| E08 | Tile overlap 0 (cửa sổ cuối dịch lùi) | 112 | gain giảm 0.06–0.22 dB | `docs/10` |
| E08b | Tile rời nhau hoàn toàn | 112 | cửa sổ nhỏ chiếm 50–75% gain | `docs/10` |
| E09 | Tile 384/64 fp32 | 1111 | 33.641 dB; +0.723 so với full-frame | `docs/10` |
| E10 | Tile cho NAFNet (không TLC), MPRNet | 112 | +0.52 / +0.54 dB ở tile 384 | `docs/10` |
| E11 | Restormer nhỏ, L1, 2 seed, 20k iter | 112 | 27.322 / 27.474 dB; spread 0.152 | `docs/11` |
| E12 | + 0.1·FFT loss | 112 | +0.002 dB vs trung bình E11 (noise) | `docs/11` |
| E13 | GDFN → FFN thường | 112 | −0.330 dB, −18.1% tham số | `docs/11` |
| E14 | MDTA không dwconv | 112 | −0.091 dB (noise) | `docs/11` |
| E11c | Cùng 5 checkpoint, tile 384/64 fp32 | 112 | kết luận không đổi | `docs/11` |
| P4 | Phân tích định tính, lỗi tile, phổ, accuracy–complexity | — | mục 8 | `docs/12` |
| E16 / E16b | Restormer blind / non-blind, Gaussian màu σ 15/25/50 | CBSD68, Kodak24, McMaster, Urban100 | khớp paper ±0.005 dB | `docs/13` |
| E16c | Restormer blind fp16 | như trên | lệch fp32 ≤ 0.0025 dB/ảnh | `docs/13` |
| E16d | Script gốc test + evaluate của Restormer | 3 bộ nhỏ | 440/440 ảnh giống hệt wrapper | `docs/13` |
| E17 | DRUNet (DPIR), giao thức chính thức | 4 bộ | khớp công bố ≤ 0.017 dB; kém Restormer 0.08–0.40 dB | `docs/13` |
| E17b | DRUNet cả ảnh một lần | 4 bộ | kém 0.06–0.33 dB khi phải pad | `docs/13` |
| E18 / E18b | Kodak24 crop 500×500 (Restormer / DRUNet) | 24 | thấp ~0.12–0.15 dB: bẫy dữ liệu | `docs/13` |
| E15 | LR sweep | — | **chưa làm** | `docs/PLAN.md` |
