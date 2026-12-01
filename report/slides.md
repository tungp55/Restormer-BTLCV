---
marp: true
theme: default
paginate: true
size: 16:9
header: 'Restormer cho khử mờ chuyển động (GoPro)'
footer: 'BTL Thị giác máy tính'
style: |
  section { font-size: 25px; }
  section h1 { font-size: 38px; color: #1f3a5f; }
  section h2 { font-size: 32px; color: #1f3a5f; }
  table { font-size: 19px; }
  pre, code { font-size: 17px; }
  .tag { background: #fff3cd; padding: 0 6px; }
---

<!-- _class: lead -->
<!-- _paginate: false -->

# Restormer: khử mờ chuyển động và khử nhiễu

Tái lập · so sánh baseline · ablation có train · phân tích

**Sinh viên:** Phạm Quang Tùng · **Môn:** Thị giác máy tính · **Lớp:** Khoa học máy tính 37

Mã nguồn: github.com/tungp55/Restormer-BTLCV (nhánh `btl`)

<!--
Ghi chú: mở đầu bằng một câu về phạm vi. Đề tài gốc có cả denoising và deblurring; trọng tâm là deblurring trên GoPro (tái lập, baseline, ablation, phân tích); denoising Gaussian màu làm ở mức tái lập + so với DRUNet (không train).
Toàn bộ chạy trên một GPU laptop 8 GB, nên có hai loại bằng chứng: (a) đánh giá checkpoint công bố, (b) tự train model nhỏ để ablation.
-->

---

## Nội dung và đối chiếu tiêu chí chấm

| # | Tiêu chí | Slide |
|---|---|---|
| 1 | Hiểu mô hình và bài toán | 3 – 7 |
| 2 | Cài đặt và chạy được, log, tái lập | 8 |
| 3 | Thực nghiệm định lượng (baseline vs model) | 9, 13, 18 |
| 4 | ≥ 2 thí nghiệm đổi hyperparameter / thành phần | 10 – 13 |
| 5 | Phân tích: vì sao, failure case, ưu/nhược, trade-off | 14 – 19 |
| 6 | Báo cáo, slide, GitHub, README, tái lập | 8, 22 |

Kết quả chính: Restormer **32.918 dB** (khớp paper) · NAFNet + TLC **33.710 dB** · tile 384 **+0.72 dB** lúc suy luận · GDFN → FFN thường **−0.33 dB** · khử nhiễu: Restormer hơn DRUNet **+0.08…+0.40 dB**.

<!--
Ghi chú: slide này là "bản đồ" cho người chấm. Mỗi tiêu chí có một khối slide.
-->

---

## Bài toán: khử mờ chuyển động (tiêu chí 1)

- Ảnh mờ = trung bình nhiều điểm cảnh theo quỹ đạo chuyển động; kernel **không biết** và **đổi theo vị trí** → bài toán ngược **ill-posed**, cần prior về ảnh tự nhiên.
- **GoPro** (Nah et al., CVPR 2017): mờ tổng hợp từ trung bình nhiều khung hình video tốc độ cao. **2103 cặp train, 1111 cặp test**, 1280×720.
- Metric: **PSNR** (MATLAB-style, uint8 RGB) và **SSIM** (basicsr 3D ≈ MATLAB để so với paper; skimage 2D chỉ tham khảo).

**Vì sao khó dùng Transformer?** Self-attention theo pixel cần ma trận (HW)×(HW): với 1280×720 là ≈ 8.5×10¹¹ phần tử. SwinIR/Uformer cắt cửa sổ → mất ngữ cảnh xa. **Restormer đổi chiều attention.**

<!--
Ghi chú: nhấn mạnh "ill-posed": nhiều ảnh sắc cho cùng một ảnh mờ. PSNR/SSIM đúng cho bài toán có ground truth, nhưng không đo trực tiếp độ sắc cảm nhận.
Con số 8.5e11 = (1280*720)^2.
-->

---

## Kiến trúc Restormer (tiêu chí 1)

```
 ảnh mờ ─ conv3×3 ─▶ Enc L1 (4 khối, C=48) ──────────────skip──────▶ Dec L1 (4 khối) ─▶ Refine (4 khối)
                       │ PixelUnshuffle                                  ▲ PixelShuffle           │ conv3×3
                       ▼                                                 │                        ▼
                     Enc L2 (6 khối, C=96) ───────────skip──────▶ Dec L2 (6 khối)           (+) ảnh mờ → ảnh sắc
                       ▼                                                 ▲
                     Enc L3 (6 khối, C=192) ──────────skip──────▶ Dec L3 (6 khối)
                       ▼                                                 ▲
                     Latent (8 khối, C=384) ─────────────────────────────┘
```

- **U-Net 4 tầng**, mỗi tầng là chồng "khối Transformer"; 26.13 M tham số (`dim=48`, `[4,6,6,8]`, refinement 4).
- Học **phần dư**: đầu ra = `conv(đặc trưng) + ảnh vào`.
- Không có position embedding → chạy với kích thước ảnh bất kỳ (pad bội số 8).

<!--
Ghi chú: sơ đồ rút gọn tự vẽ từ restormer_arch.py. Down = conv + PixelUnshuffle, Up = conv + PixelShuffle, skip là torch.cat.
Mỗi tầng giữ 48 kênh mỗi head (48/1, 96/2, 192/4, 384/8): dùng khi giải thích ma trận attention 48×48.
-->

---

## MDTA: attention theo kênh (thành phần mới #1)

Khối: `x ← x + MDTA(LN(x))`, rồi `x ← x + GDFN(LN(x))`.

- **Token = kênh**, không phải pixel. `q, k, v ∈ ℝ^{C_h × HW}`, `q`, `k` chuẩn hoá L2 theo trục HW
- `A = softmax(τ · q kᵀ) ∈ ℝ^{C_h × C_h}`, đầu ra `A · v` (τ học được, mỗi head một giá trị)
- Trước đó: conv 1×1 rồi **depthwise conv 3×3** trên q, k, v → thêm ngữ cảnh cục bộ

| | Attention theo pixel | **MDTA (theo kênh)** |
|---|---|---|
| Ma trận attention | (HW)×(HW) ≈ 8.5×10¹¹ | **48×48 = 2304** |
| Chi phí | O((HW)²·C) | **O(HW·C²), tuyến tính theo pixel** |
| Toàn cục? | có | **có** (mỗi phần tử A là tích vô hướng trên mọi pixel) |

<!--
Ghi chú: trả lời "vì sao tuyến tính": q·kᵀ tốn C_h·C_h·HW, A·v tốn tương tự → tổng O(HW·C·C_h).
Cách đọc: A là ma trận trộn kênh do toàn ảnh quyết định, áp lên mọi pixel = "conv 1×1 thích nghi theo ảnh".
Hệ quả cho phần phân tích: A tính từ mọi pixel đưa vào, nên kết quả phụ thuộc vùng ảnh đưa vào (toàn khung hay tile).
-->

---

## GDFN, progressive learning, loss (thành phần mới #2, #3)

**GDFN** (FFN có cổng + depthwise conv):
`conv1×1 (C→2h) → depthwise 3×3 → chia đôi x1, x2 → GELU(x1) ⊙ x2 → conv1×1 (h→C)`, h = 2.66·C

**Progressive learning** (YAML của tác giả, 8 GPU, 300k iter):

| Patch | 128 | 160 | 192 | 256 | 320 | 384 |
|---|---|---|---|---|---|---|
| Batch/GPU | 8 | 5 | 4 | 2 | 1 | 1 |
| Iter | 92k | 64k | 48k | 36k | 36k | 24k |

**Loss: L1** (không có loss tần số/perceptual/GAN). AdamW 3·10⁻⁴ → cosine 10⁻⁶, grad clip, lật/xoay.

<!--
Ghi chú: gating cho phép "chọn" đặc trưng đi tiếp; dwconv cho FFN ngữ cảnh lân cận, bù cho attention theo kênh vốn không có tính cục bộ theo vị trí.
Progressive: train patch nhỏ rẻ, cuối lịch thấy patch lớn để giảm khoảng cách train/test. Với nhóm, model đầy đủ chỉ vừa batch 2×128 trên 8 GB nên KHÔNG train lại được; đây là gốc của việc dùng model nhỏ ở P3.
-->

---

## Khác biệt so với hai baseline (tiêu chí 1)

| | MPRNet (CVPR'21) | NAFNet (ECCV'22) | **Restormer** (CVPR'22) |
|---|---|---|---|
| Cấu trúc | 3 stage nối tiếp | 1 U-Net đơn giản | 1 U-Net Transformer |
| Ngữ cảnh toàn cục | channel attention (global pool) | simplified channel attention (global pool) | **MDTA (C×C từ mọi pixel)** |
| Phi tuyến | PReLU | **không có** (SimpleGate) | GELU trong cổng |
| Loss | Charbonnier + 0.05·edge, mỗi stage | PSNR loss | L1 |
| Params / GFLOPs@256² (đo) | 20.13 M / 759 | 67.89 M / 63 | 26.13 M / 155 |

**TLC** (NAFNet, test-time): thay global pool bằng pool cửa sổ cục bộ (≈ 384 px) vì train patch 256, test 1280×720.
Số công bố 33.69 dB của NAFNet là **bản có TLC**.

<!--
Ghi chú: ba model đều có một phép gom thống kê toàn cục theo kênh (pooling hoặc MDTA): điểm này quan trọng ở phần tiling. MPRNet là baseline trong bảng paper Restormer; NAFNet là baseline mạnh KHÔNG có attention để trả lời "có cần Transformer không?".
-->

---

## Cài đặt, log và tái lập (tiêu chí 2, 6)

- **Máy:** RTX 4060 Laptop **8 GB**, i7-14650HX, **14 GB RAM**. Repo gốc PyTorch 1.8 → dùng **PyTorch 2.5.1 + CUDA 12.4**; sửa tương thích trong `patches/` (4 file: `np.int`, `.pth` thay `setup.py develop`, bỏ `train.sh` 8 GPU).
- **Dữ liệu:** GoPro_Large, 16 824 patch 512×512 để train, 1111 ảnh test; tập con **112 ảnh** (mỗi ảnh thứ 10) cho so sánh biến thể. **Checkpoint:** SHA-256 + `load_state_dict(strict=True)` đã kiểm tra.
- **Giao thức:** full-frame, **fp16** autocast (fp32 **OOM** trên 8 GB; fp16 ≈ fp32 ≤ 0.0005 dB), metric tính từ PNG, kiểm định ghép cặp.
- **Không sửa `Restormer/`:** phần mở rộng ở `ext/` + `scripts/train_ext.py`.

```
scripts/run.sh <EXP_ID> -- <lệnh>  →  runs/<EXP_ID>/<timestamp>/ command.sh · env.txt · meta.json · stdout.log · metrics.json · per_image.csv
                                      results/experiments.csv (1 dòng/attempt)
```
**46 attempt, 39 hợp lệ** (7 `valid=no`: 1 OOM + 6 smoke), tổng **≈ 15.3 giờ GPU**. README: **một lệnh cho mỗi experiment E01–E14**.

<!--
Ghi chú: fp32 full-frame OOM ngay ảnh đầu (attempt E03 đầu tiên, giữ làm bằng chứng, valid=no).
Demo nhanh nếu được hỏi: mở runs/E04_gopro_eval_fullframe_fp16/latest/ và chỉ command.sh, env.txt, metrics.json.
-->

---

## Kết quả định lượng chính (tiêu chí 3)

GoPro test, **1111 ảnh**, full-frame, fp16, cùng bộ đánh giá:

| Model | PSNR (dB) | SSIM | Công bố | Params | GFLOPs@256² | s/ảnh |
|---|---|---|---|---|---|---|
| MPRNet | 32.658 | 0.9589 | 32.66 / 0.959 | 20.13 M | 759.4 | 1.87 |
| **Restormer** | **32.918** | **0.9611** | 32.92 / 0.961 | 26.13 M | 154.9 | 1.41 |
| NAFNet + TLC | **33.710** | 0.9668 | 33.69 / 0.967 | 67.89 M | 63.0 | 0.66 |
| (ảnh mờ) | 25.640 | 0.8597 | | | | |

- **Cả ba khớp số công bố ≤ 0.02 dB.** Ghép cặp: NAFNet − Restormer **+0.792 dB** (CI [0.731, 0.853], 87.1% ảnh); Restormer − MPRNet **+0.260 dB**.
- **Bất ngờ:** NAFNet (CNN, không attention) hơn Restormer, ít FLOPs hơn **2.5×**, nhanh hơn **2.1×**. TLC đóng góp **+0.549 dB** (112 ảnh); NAFNet + TLC ≈ Restormer tile 384.
- E03 (tile 720) = 33.228 dB, cao hơn paper 0.31 dB là **do tiling**, không phải model tốt hơn.

<!--
Ghi chú: "vì sao E03 khác paper": paper đánh giá full-frame; E03 phải dùng tile 720 vì OOM; tile làm thống kê attention gần với lúc train hơn. Số để so với paper là E04.
Không viết "tái lập chính xác": không có MATLAB nên SSIM (b) chỉ là xấp xỉ.
"Transformer vs CNN" không quyết định kết quả trên GoPro; quan sát tương quan, chưa nhân quả.
-->

---

## Thí nghiệm 1: kích thước tile lúc suy luận (tiêu chí 4)

Hyperparameter suy luận: kích thước cửa sổ (E05, 112 ảnh, fp32):

| full-frame | tile 720 | tile 512 | tile 384 | tile 256 |
|---|---|---|---|---|
| 32.828 | 33.115 (+0.287) | 33.416 (+0.588) | **33.504 (+0.676)** | 33.493 (+0.665) |

![bg right:42% fit](../results/E05_tile_sweep.png)

- **E09** (đủ 1111 ảnh, tile 384/64): **33.641 dB, +0.723 dB** (CI [0.670, 0.776]), tốt hơn ở **94.9%** ảnh, **11/11** sequence.
- **+0.728 dB trên 999 ảnh** không dùng để chọn tile 384: không lạc quan do chọn tham số.
- Chi phí: 4.67 s/ảnh (so với 1.41 s), VRAM 1.4 GiB (so với 4.2).
- **Đây là cải thiện lúc test**; số so với paper vẫn là 32.918.

<!--
Ghi chú: "vì sao tiling giúp?": giả thuyết là lệch thống kê toàn cục theo kênh giữa train patch nhỏ và test ảnh lớn. Slide kế tiếp là các bằng chứng đã đo.
-->

---

## Vì sao tile giúp? Cửa sổ nhỏ hay ensemble? (E08b, E10)

| Tile | Tổng gain | **Cửa sổ nhỏ** (tile rời nhau) | Vùng chồng | % do cửa sổ nhỏ |
|---|---|---|---|---|
| 384 | +0.676 | **+0.465** | +0.211 | 69% |
| 720 | +0.287 | **+0.214** | +0.073 | 75% |

- Tile **rời nhau hoàn toàn** (không pixel nào được trung bình) vẫn hơn full-frame → **cửa sổ nhỏ chiếm 50–75%**.
- "Trung bình" ở vùng chồng thực chất **vá đường nối** (sát đường nối tile rời mất 1.4–2.4 dB).
- **Không riêng Restormer** (E10, tile 384): NAFNet **+0.519**, MPRNet **+0.541**, Restormer +0.676. Giả thuyết "CNN thuần không bị" **bị bác bỏ**: cả ba đều có pooling toàn cục theo kênh.
- NAFNet không TLC + tile 384 ≈ NAFNet + TLC (−0.030 dB): **TLC và tile sửa cùng một thứ**.

<!--
Ghi chú: cơ chế vẫn là GIẢ THUYẾT: pooling/attention toàn cục tính trên vùng lớn gấp 6-56 lần patch train nên lệch phân phối. Chưa đo trực tiếp thống kê kênh ở train vs test; chưa có model "thuần cục bộ" để đối chứng.
-->

---

## Thí nghiệm 2: ablation có train, Restormer nhỏ (tiêu chí 4)

Model nhỏ: `dim 24, [2,3,3,4], refinement 2` = **3.8 M**, 16 824 patch, patch 128 × batch 8, **20k iter** (~1 h 40/run), đánh giá full-frame fp16 trên 112 ảnh. Mỗi biến thể đổi **đúng một dòng config**:

| Run | Thay đổi | Giả thuyết |
|---|---|---|
| **E11** | mốc, loss L1, **2 seed (100, 200)** | độ dao động giữa seed = **noise floor** |
| **E12** | loss L1 → **L1 + 0.1·FFT** | loss tần số giúp khôi phục cạnh |
| **E13** | GDFN → **FFN thường** (bỏ cổng + dwconv) | GDFN đóng góp |
| **E14** | MDTA **bỏ depthwise conv** trên Q/K/V | phần cục bộ của MDTA đóng góp |

Cài đặt không sửa Restormer: `ext/archs.py` (lớp con `Restormer`), `ext/losses.py`, đăng ký theo tên trong YAML.

<!--
Ghi chú: vì sao model nhỏ: model đầy đủ chỉ vừa batch 2×128 trên 8 GB, không progressive. Câu hỏi chỉ là tương đối: đổi một yếu tố thì PSNR đổi bao nhiêu SO VỚI dao động giữa seed.
-->

---

## Kết quả ablation (tiêu chí 3, 4)

| Run | PSNR (dB) | Δ vs TB E11 | Δ / spread | Params | Trên noise? |
|---|---|---|---|---|---|
| E11 seed 100 / 200 | 27.322 / 27.474 | ∓0.076 | | 3.813 M | (mốc) |
| E12 + FFT loss | 27.401 | **+0.002** | 0.01 | 3.813 M | không |
| E13 FFN thường | 27.068 | **−0.330** | **2.2** | **3.121 M (−18%)** | **có** |
| E14 MDTA không dwconv | 27.307 | −0.091 | 0.6 | 3.763 M | không |

![w:980](../results/P3_ablation.png)

**Noise floor = 0.152 dB** (1 bậc tự do; ngưỡng "trên noise" ≈ 0.263 dB). **GDFN → FFN thường mất 0.33 dB**: trên noise nhưng **lẫn capacity** (−18% tham số). **FFT loss và dwconv của MDTA: không phân biệt được với noise** (không phải "bằng 0"). Cùng kết luận khi suy luận tile 384 (E11c).

<!--
Ghi chú: CI ghép cặp theo ảnh KHÔNG gồm dao động giữa các lần train: seed 200 tốt hơn seed 100 ở 86.6% ảnh. Chỉ dùng CI theo ảnh sẽ kết luận sai (E12 "có ý nghĩa" so với seed 100 và ngược lại so với seed 200).
Cùng seed 100 cho E12-E14 nhưng cuDNN không tất định. Chưa chạy E12 với norm='ortho'.
-->

---

## Phân tích lỗi và ví dụ định tính (tiêu chí 5)

![h:300](../results/figures/P4_tile_failure_stats.png)

- **57/1111 ảnh (5.1%)** tile thua full-frame; **37/57 thua ≤ 0.25 dB** (cỡ nhiễu), chỉ **8 ảnh > 1 dB**. Ảnh thua là **ảnh gần sắc**: gain của tile giảm từ **+1.0 dB** (mờ nặng) xuống **−0.14 dB** (gần sắc); 85% ảnh gần sắc bị thua. Thua lớn = sai số cấu trúc **trong một cửa sổ**, không ở đường nối, không lệch màu/độ sáng.
- Hai thái cực: `GOPR0854_11_00-000080`: Restormer/MPRNet full-frame gần như **không khử mờ** (25.4 / 25.5 dB, input 22.5), tile/NAFNet + TLC **31.6 / 32.3 dB**; `GOPR0384_11_00-000086`: tile thua **−6.24 dB** ở một vùng (hình đầy đủ: báo cáo, mục 8.1).

<!--
Ghi chú: phân tích thăm dò, p-value không hiệu chỉnh; 29/57 thua nằm ở một sequence (GOPR0396) nên các ảnh không độc lập. Nguyên nhân "cảnh cần ngữ cảnh toàn cục" là giả thuyết. Hình định tính: results/figures/P4_qual_best_tile_gain.png, P4_qual_worst_tile_loss.png.
-->

---

## Phổ tần số (tiêu chí 5)

![bg right:48% fit](../results/figures/P4_spectrum.png)

- **Tile giảm sai số ở mọi dải** bước sóng (−7% đến −18%, nhiều nhất ở 4–8 px) mà **không đổi phổ công suất**: không phải thêm chi tiết tần số cao, cũng không phải sửa lệch màu/độ sáng.
- **Loss FFT (E12):** tổng sai số = 0.998 × TB E11; từng dải lệch trong ±3%, cùng cỡ chênh giữa hai seed → **không phân biệt được**.
- Mọi model mất phần lớn năng lượng GT ở tần số cao (output/GT ≈ 0.25 ở Nyquist): đặc trưng của model tối ưu L1/PSNR.

<!--
Ghi chú: phân tích trên luma, 5 dải bước sóng (Parseval). Gợi ý nhỏ (2-4% dịch sai số từ dải mịn sang dải thô ở E12) chỉ có 1 run E12 + 2 seed E11, chưa kết luận.
-->

---

## Accuracy–complexity trade-off (tiêu chí 5)

![bg right:50% fit](../results/figures/P4_accuracy_complexity.png)

| (1111 ảnh) | PSNR | GFLOPs | s/ảnh |
|---|---|---|---|
| NAFNet + TLC | **33.710** | **63** | **0.66** |
| Restormer tile 384 | 33.641 | 155 (×1.9 ảnh) | 4.67 |
| Restormer full | 32.918 | 155 | 1.41 |
| MPRNet | 32.658 | 759 | 1.87 |

- NAFNet + TLC tốt nhất ở PSNR/FLOPs/thời gian, nhưng nhiều tham số nhất (67.9 M).
- **Tham số không dự đoán FLOPs/tốc độ** (MPRNet ít tham số nhất, nhiều FLOPs nhất).
- Tile 384 đổi **3.3×** thời gian lấy **+0.72 dB**, VRAM giảm 4.2 → 1.4 GiB.

<!--
Ghi chú: hai tập ảnh (1111 và 112) không bao giờ trộn trên cùng một trục. Thời gian là ước lượng trên GPU dùng chung, khác ngày/precision; tile 384 chưa chạy ở fp16. "×1.9 ảnh" = GFLOPs/ảnh ước lượng 4182 so với 2178.
-->

---

## Ưu/nhược của Restormer và giải thích tile (tiêu chí 5)

**Ưu:** attention toàn cục **tuyến tính theo độ phân giải** (full-frame 1280×720 trong 4.2 GiB); chất lượng cạnh tranh (hơn MPRNet +0.26 dB, ít FLOPs hơn 4.9×); GDFN đóng góp đo được (−0.33 dB khi bỏ).

**Nhược:** không phải model tốt nhất trên GoPro (NAFNet + TLC +0.79 dB, 2.5× ít FLOPs); **nhạy với kích thước vùng suy luận** (0.72 dB); khó train (8 GPU, progressive); chậm hơn NAFNet 2.1×; mất chi tiết tần số cao nhất.

**Tile: đã đo vs giả thuyết**
- <span class="tag">Đã đo</span> cửa sổ nhỏ (không phải ensemble/precision), không riêng Restormer, phụ thuộc mức mờ, giảm sai số mọi dải, có cả ở model nhỏ train từ đầu.
- <span class="tag">Giả thuyết</span> lệch thống kê toàn cục theo kênh giữa patch train và ảnh test. **Chưa đo trực tiếp**; chưa có model "thuần cục bộ" để đối chứng.

<!--
Ghi chú: Thí nghiệm kiểm chứng đề xuất (chưa chạy): ghi thống kê kênh/ma trận attention ở patch train vs full-frame vs tile; TLC cho Restormer; tile 128-192.
-->

---

## Khử nhiễu Gaussian màu: Restormer vs DRUNet (tiêu chí 3, 5)

PSNR (dB), σ = 15 / 25 / 50, cùng ảnh nhiễu (seed 0); Restormer blind = một checkpoint cho mọi σ.

| Bộ | DRUNet | **Restormer blind** | Δ |
|---|---|---|---|
| CBSD68 | 34.30 / 31.69 / 28.51 | **34.39 / 31.78 / 28.59** | +0.08…+0.09 |
| Kodak24 | 35.31 / 32.89 / 29.87 | **35.44 / 33.02 / 30.00** | +0.13 |
| McMaster | 35.41 / 33.15 / 30.08 | **35.55 / 33.31 / 30.29** | +0.15…+0.20 |
| Urban100 | 34.83 / 32.61 / 29.61 | **35.06 / 32.91 / 30.02** | +0.23…+0.40 |

- **Tái lập:** khớp Bảng 5 của paper ±0.005 dB (12/12 ô); script gốc cho ảnh giống hệt wrapper (440/440).
- Restormer thắng **626/630** cặp ảnh–σ; lợi thế lớn nhất ở **Urban100** (cấu trúc lặp, ảnh lớn) và tăng theo σ.
- **Cái giá:** ít tham số hơn 20% nhưng **chậm 4–6×**, **VRAM 7–10×** (fp32); Urban100 fp32 không vừa 8 GB.

<!--
Ghi chú: DRUNet được cho đúng σ thật (có lợi cho DRUNet) mà Restormer blind vẫn hơn. Không kết luận "Transformer > CNN": ở GoPro NAFNet (CNN, 2022) hơn Restormer; DRUNet (2020) cũ hơn. Bẫy dữ liệu: Kodak24 bản crop 500x500 làm thấp 0.12-0.15 dB, phát hiện nhờ đối chiếu số công bố.
-->

---

![bg contain](../results/figures/P5_qualitative_sigma50.png)

<!--
Ghi chú: sigma=50, ảnh chọn theo trung vị chênh lệch (không chọn tay). Khác biệt giữa hai model nhỏ so với khác biệt với ảnh gốc; chi tiết nhỏ đã mất dưới nhiễu.
-->

---

## Giới hạn (trung thực)

- **Không train đầy đủ:** model 26.1 M chỉ vừa batch 2×128 trên 8 GB, không progressive. Số model đầy đủ là **checkpoint công bố**.
- **Model nhỏ, ngắn:** 3.8 M, 20k iter (~1/70 số mẫu của paper); chỉ so *tương đối* giữa các biến thể (thấp hơn Restormer đầy đủ ~5.4 dB).
- **Mẫu nhỏ:** E11 chỉ 2 seed (noise floor 1 bậc tự do), E12–E14 một seed; delta < ~0.26 dB **không phát hiện được**. Tile/baseline/ablation trên 112 ảnh; p-value chưa hiệu chỉnh.
- **GPU laptop dùng chung:** thời gian chỉ là ước lượng; E13 lẫn capacity; E12 mới thử một trọng số + một chuẩn hoá FFT.
- **Denoising chỉ đánh giá:** Gaussian màu, một seed nhiễu, một baseline; không train. Cơ chế của hiện tượng tile mới là **giả thuyết**.

<!--
Ghi chú: nói giới hạn trước khi bị hỏi. "Không phát hiện được" khác "bằng 0".
-->

---

## Kết luận

1. **Tái lập:** Restormer full-frame fp16 = **32.918 dB / 0.9611** (paper 32.92 / 0.961); MPRNet 32.658, NAFNet + TLC 33.710 (đều khớp ≤ 0.02 dB). Restormer > MPRNet nhưng **< NAFNet**.
2. **Hyperparameter suy luận:** tile 384/64 **+0.72 dB** (1111 ảnh); chủ yếu do **cửa sổ nhỏ**, không riêng Restormer; không phải model tốt hơn paper.
3. **Ablation có train:** noise floor **0.15 dB**; **GDFN → FFN thường −0.33 dB** (trên noise, lẫn capacity); **FFT loss +0.00** và **MDTA không dwconv −0.09**: chưa phân biệt được.
4. **Phân tích:** tile thua ở 5.1% ảnh (gần sắc); sai số giảm ở mọi dải; NAFNet + TLC tối ưu về chất lượng/FLOPs/thời gian.
5. **Khử nhiễu:** Restormer khớp paper, hơn DRUNet **+0.08…+0.40 dB** nhưng chậm 4–6×; kiến trúc Transformer không tự động thắng (GoPro: thua NAFNet).

**Hướng tiếp:** đo thống kê toàn cục theo kênh train vs test, TLC cho Restormer, thêm seed, E12 `ortho`, LR sweep, denoising với nhiều seed nhiễu và nhiễu thật (SIDD).

---

## Mã nguồn, tái lập và hỏi đáp (tiêu chí 6)

- **GitHub:** github.com/tungp55/Restormer-BTLCV (nhánh `btl`): `README.md` (cài đặt + **một lệnh cho mỗi experiment E01–E18**), `docs/00`–`13` (nhật ký từng bước), `runs/` (command, env, log, `metrics.json`, `per_image.csv` của 47 attempt hợp lệ), `results/` (bảng + hình, dựng lại bằng `scripts/summarize_*.py`, `scripts/p4_*.py`).
- `Restormer/` và `baselines/` **không bị sửa** (`patches/`, `baselines/README.md` ghi commit + SHA-256).
- Báo cáo: `report/report.md`; chuẩn bị hỏi đáp: `report/qa_prep.md`.

# Cảm ơn thầy/cô và các bạn. Câu hỏi?

<!--
Ghi chú: nếu được hỏi "tái lập thế nào?": README mục 4 (cài đặt) và mục 5 (bảng lệnh). Chỉ attempt valid=yes trong results/experiments.csv được dùng.
Các câu dễ gặp (xem qa_prep.md): vì sao attention tuyến tính, vì sao tile giúp, vì sao FFT loss không giúp, vì sao E03 khác paper, P3 có công bằng không, vì sao NAFNet hơn Restormer, vì sao Restormer hơn DRUNet ở denoising mà thua NAFNet ở deblurring.
-->
