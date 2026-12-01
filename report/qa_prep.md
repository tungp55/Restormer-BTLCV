# Phụ lục: chuẩn bị trả lời câu hỏi (Q&A)

Các câu hỏi giám khảo có thể hỏi, kèm câu trả lời ngắn dựa trên kết quả của nhóm (chi tiết và nguồn số liệu: `report/report.md`, `docs/`, `results/`). Nguyên tắc khi trả lời: nói rõ **đã đo** hay **giả thuyết**, nêu số cụ thể và số ảnh, thừa nhận giới hạn trước khi bị hỏi.

**Mục lục:** A. Kiến trúc · B. Tiling · C. Loss và ablation · D. Giao thức và tái lập · E. Phạm vi và giới hạn

---

## A. Hiểu mô hình

### 1. Vì sao attention "transposed" (MDTA) tuyến tính theo độ phân giải?

Vì token là **kênh**, không phải pixel. Với mỗi head, `q, k, v ∈ ℝ^{C_h×HW}`; ma trận attention `A = softmax(τ·q kᵀ)` có kích thước C_h×C_h (48×48 ở mọi tầng của model đầy đủ), không phụ thuộc H, W. Chi phí tính `q kᵀ` và `A·v` đều là C_h·C_h·HW, nên tổng O(HW·C·C_h), tuyến tính theo số pixel; attention theo pixel là O((HW)²·C) với ma trận (HW)×(HW) ≈ 8.5×10¹¹ phần tử ở ảnh 1280×720. Mỗi phần tử của A là tích vô hướng trên **toàn bộ** HW pixel nên attention vẫn toàn cục.

### 2. MDTA mất gì so với attention theo pixel?

Attention theo pixel cho mỗi pixel một trọng số riêng tới từng pixel khác (quan hệ không gian rõ ràng). MDTA chỉ tính **một ma trận trộn kênh cho cả ảnh**, áp giống nhau lên mọi pixel (giống "conv 1×1 thích nghi theo ảnh"). Tính nhạy theo vị trí đến từ `v` và từ **depthwise conv 3×3**. Nhóm kiểm tra phần depthwise conv ở E14: bỏ đi mất 0.091 dB, **nằm trong nhiễu** (noise floor 0.152 dB) nên chưa kết luận được là nó quan trọng.

### 3. GDFN khác FFN thường chỗ nào, và thực nghiệm của nhóm nói gì?

GDFN = conv 1×1 mở rộng kênh lên 2h, depthwise conv 3×3, chia đôi, `GELU(x1) ⊙ x2` (cổng), conv 1×1 thu về C. FFN thường chỉ có `Linear → GELU → Linear` cho từng pixel. E13 (thay GDFN bằng FFN thường, cùng độ rộng) mất **0.330 dB** (2.2 × seed spread, thấp hơn cả hai seed E11), là hiệu ứng duy nhất vượt noise trong P3. Lưu ý FFN thường cũng ít hơn 18.1% tham số, nên chưa tách được "cổng + dwconv" khỏi "capacity".

### 4. Progressive learning là gì? Vì sao nhóm không làm?

Lịch train của paper tăng dần patch (128 → 384) và giảm batch (8 → 1 mỗi GPU, 8 GPU), 300k iter, nhằm vừa tiết kiệm lúc đầu vừa cho model thấy patch lớn gần với ảnh test. Model đầy đủ trên RTX 4060 8 GB chỉ vừa batch **2×128 ở fp32** (E01), tức không thể làm patch tới 384, nên ước tính train đầy đủ cỡ hàng tháng. Nhóm dùng checkpoint công bố cho model đầy đủ, và model nhỏ (3.8 M) train patch cố định 128 cho phần ablation.

### 5. Restormer khác MPRNet và NAFNet thế nào?

MPRNet: 3 stage nối tiếp, channel attention, loss Charbonnier + 0.05·edge ở mỗi stage. NAFNet: một U-Net đơn giản, bỏ hàm kích hoạt (thay bằng SimpleGate), channel attention đơn giản, PSNR loss. Restormer: một U-Net Transformer với MDTA + GDFN, loss L1. Cả ba đều có một phép gom thống kê toàn cục theo kênh (pooling hoặc MDTA).

---

## B. Tiling

### 6. Vì sao tiling giúp? (đã đo vs giả thuyết)

**Đã đo (E05, E08b, E09, E10, P4):** gain +0.723 dB trên 1111 ảnh (94.9% ảnh, 11/11 sequence; +0.728 dB trên 999 ảnh không dùng để chọn tile 384); do **cửa sổ nhỏ hơn**, không do ensemble hay precision (tile rời nhau vẫn +0.21 đến +0.47 dB; fp16 = fp32 ≤ 0.0005 dB); **không riêng Restormer** (NAFNet +0.519, MPRNet +0.541 ở tile 384); phụ thuộc độ mờ của ảnh. **Giả thuyết (chưa đo trực tiếp):** model có phép gom thống kê toàn cục theo kênh (MDTA, global pooling) được train trên patch 128–384 hoặc 256, còn test full-frame 1280×720 lấy thống kê trên vùng lớn gấp 6–56 lần, nên lệch phân phối; cửa sổ nhỏ đưa thống kê về cỡ lúc train. Thí nghiệm kiểm chứng đề xuất (chưa chạy): ghi thống kê kênh / ma trận attention ở patch train, full-frame và tile; TLC cho Restormer; tile 128–192.

### 7. Có phải gain đến từ việc lấy trung bình ở vùng chồng (ensemble)?

Phần lớn là không. E08b dùng tile **rời nhau hoàn toàn** (không pixel nào được trung bình) và vẫn hơn full-frame +0.336 / +0.465 / +0.398 / +0.214 dB ở tile 256 / 384 / 512 / 720, tức cửa sổ nhỏ chiếm 50–75% gain. Vùng chồng thêm +0.07 đến +0.33 dB, nhưng chủ yếu là **vá đường nối**: sát đường nối (0–8 px) tile rời nhau *mất* 1.4–2.4 dB, overlap thu hồi; ở phần trong (≥ 64 px cách đường nối) tile rời nhau = tile chồng lấn.

### 8. Tile 384 có "tốt hơn" paper không? Có công bố 33.641 dB được không?

Không. Tile là thay đổi **lúc suy luận**, không đổi trọng số. Số để so với paper là **E04 (full-frame fp16): 32.918 dB / 0.9611**, khớp 32.92 / 0.961. 33.641 dB phải ghi rõ "tile 384/64, fp32".

### 9. Vì sao E03 (33.228 dB) khác paper (32.92 dB)?

Paper đánh giá full-frame; fp32 full-frame bị OOM trên 8 GB, nên E03 buộc phải dùng tile 720/64. Tile 720 làm thống kê toàn cục gần lúc train hơn nên cho +0.31 dB (E04 − E03 = −0.310 dB, CI [−0.337, −0.283], E04 tốt hơn ở chỉ 67/1111 ảnh). Khi chạy full-frame fp16 (E04) ta được 32.918 dB, khớp paper trong ±0.002 dB. Một probe 12 ảnh (không log) đã gợi ý điều này trước khi E04 chạy.

### 10. Vì sao tile thua full-frame ở 57 ảnh?

5.1% ảnh; **37/57 thua ≤ 0.25 dB** (cỡ nhiễu), chỉ 8 ảnh thua > 1 dB. Ảnh thua là ảnh **gần sắc**: gain của tile giảm đơn điệu từ +1.0 dB (mờ nặng) xuống −0.14 dB (`blur_ratio` > 0.85), 85% ảnh gần sắc bị thua. Thua lớn là sai số cấu trúc **trong một cửa sổ** (không ở đường nối, không phải lệch màu/độ sáng). Nguyên nhân "cảnh cần ngữ cảnh toàn cục" là giả thuyết; 29/57 ảnh thua nằm ở một sequence nên các ảnh không độc lập.

---

## C. Loss và ablation

### 11. Vì sao loss FFT không giúp (E12)?

Δ = **+0.002 dB** so với trung bình hai seed E11 (bằng 0.01 × seed spread), nằm giữa hai seed (27.322 < 27.401 < 27.474): **không phân biệt được với noise**. Số hạng FFT thực tế chiếm ~5–6× L1 (chuẩn hoá `backward` như MIMO-UNet/DeepRFT), nên không phải "FFT quá yếu" mà là hiệu ứng ròng gần 0; số hạng L1 cuối train bằng E11 (0.0225 vs 0.0222). Phân tích phổ: tổng sai số = 0.998 × TB E11, từng dải lệch ±3% (cùng cỡ chênh giữa hai seed). **Giới hạn:** chỉ một trọng số (0.1) và một chuẩn hoá (`backward`); `ortho` chưa chạy, nên kết luận chỉ đúng cho cấu hình đã chạy; và "không phân biệt được" khác "bằng 0".

### 12. So sánh trong P3 có công bằng không?

Công bằng ở: cùng dữ liệu (toàn bộ 16 824 patch), cùng số iter (20k) và lịch lr, cùng patch/batch, cùng seed 100 cho các biến thể, cùng giao thức đánh giá, luôn lấy checkpoint iter 20 000, và mỗi biến thể khác E11 **đúng một dòng config** (`diff` trong `docs/11`). Không hoàn toàn công bằng/đáng ngờ ở: (1) E13 đổi cả capacity (−18.1% tham số, −20.9% GFLOPs); (2) chỉ 1 seed cho E12–E14, 2 seed cho E11; (3) cuDNN không tất định nên cùng seed vẫn dao động; (4) 20k iter chưa hội tụ, tác động có thể khác ở 300k iter.

### 13. Noise floor 0.15 dB từ hai seed có đáng tin không?

Chỉ là ước lượng thô: n = 2 nên **1 bậc tự do** (s = 0.107 dB). Vì vậy ngưỡng "trên noise" (|Δ| > 0.263 dB, = 2 × 0.131) là khiêm tốn, và delta nhỏ hơn ~0.26 dB **không phát hiện được** (không có nghĩa bằng 0). Điều đáng nhớ: CI ghép cặp theo ảnh **không** gồm dao động giữa các lần train; seed 200 tốt hơn seed 100 ở 86.6% ảnh. Một seed thứ ba cho E11 sẽ siết lại; chưa chạy.

### 14. Có thể suy ra từ model nhỏ 20k iter cho model đầy đủ không?

Không chắc. Model nhỏ 3.8 M tham số, ~1/70 số mẫu của lịch train của paper, thấp hơn Restormer đầy đủ ~5.4 dB; chỉ dùng để so **tương đối** giữa các biến thể. Kết quả E13 (−0.33 dB) cùng hướng và cùng cỡ với Bảng 7 của paper (theo bản HTML, chưa đối chiếu PDF) ở nhiệm vụ denoising, nhưng nhiệm vụ, quy mô và số iter khác nhau nên chỉ coi là "không mâu thuẫn".

---

## D. Giao thức và tái lập

### 15. Vì sao dùng fp16? Có làm lệch kết quả không?

Full-frame fp32 của Restormer bị OOM trên 8 GB ngay ảnh đầu (E03, attempt đầu, giữ làm bằng chứng); fp16 autocast vừa 4.2 GiB. Đã kiểm tra: Restormer tile 720 fp16 vs fp32 ≤ 0.0005 dB (E05), NAFNet + TLC fp16 vs fp32 −0.0003 dB (E07d). Với MPRNet và Restormer full-frame không có fp32 để so, nhưng hai kiểm tra trên cho thấy fp16 an toàn.

### 16. Tập con 112 ảnh có đại diện không?

Là mỗi ảnh thứ 10 của danh sách test, trải đều 11 sequence. PSNR trên 112 ảnh thấp hơn trên 1111 ảnh ~0.1 dB cho cùng model (Restormer full-frame 32.828 vs 32.918), nên nhóm **không trộn hai tập trong cùng một so sánh**. Kết quả quan trọng đều được xác nhận trên 1111 ảnh (E09), và E09 trên 112 ảnh trùng E05 từng ảnh (sai khác 0.000000 dB). CI trên 112 ảnh rộng hơn (±0.15–0.2 dB cho "so với full-frame").

### 17. Dùng SSIM nào? Có khớp paper không?

**SSIM (b)** = `basicsr` 3D (bản trong repo Restormer, nhằm khớp hàm `ssim` MATLAB trên ảnh RGB): Restormer 0.9611 (paper 0.961), MPRNet 0.9589 (0.959), NAFNet 0.9668 (0.967 / readme 0.9668). **SSIM (a)** = `skimage` 2D theo kênh cho giá trị thấp hơn ~0.02 (0.9398 cho Restormer) do định nghĩa khác, chỉ để tham khảo. Máy không có MATLAB nên SSIM (b) chỉ là xấp xỉ.

### 18. Ai kiểm chứng được kết quả của nhóm? Tái lập bằng cách nào?

Mọi lần chạy đi qua `scripts/run.sh`, lưu `command.sh`, `env.txt`, `stdout.log`, `metrics.json`, `per_image.csv` trong `runs/<EXP_ID>/<attempt>/` và một dòng trong `results/experiments.csv` (46 attempt, 39 hợp lệ; 7 `valid=no` được giữ làm bằng chứng). `README.md` có một lệnh cho mỗi experiment E01–E14; bảng và hình dựng lại bằng `scripts/summarize_*.py`, `scripts/p4_*.py`. Checkpoint có SHA-256 trong `docs/06` và `baselines/README.md`. Ảnh output và checkpoint không nằm trong git nên cần tải/chạy lại.

---

## E. Phạm vi và giới hạn

### 19. NAFNet hơn Restormer, vậy có nên dùng Restormer không?

Cùng giao thức full-frame fp16 trên 1111 ảnh: NAFNet + TLC hơn +0.792 dB (87.1% ảnh), với 2.5× ít FLOPs, 2.1× nhanh hơn, nhưng nhiều tham số hơn 2.6×. Ngay cả Restormer tile 384 vẫn kém NAFNet + TLC 0.069 dB (CI [+0.042, +0.097]). Vậy **trên GoPro, Restormer không phải lựa chọn tốt nhất về chất lượng/FLOPs/thời gian**. Ưu điểm Restormer: attention toàn cục tuyến tính, hơn MPRNet +0.26 dB với ít FLOPs hơn 4.9×, một kiến trúc dùng chung cho nhiều tác vụ (ta mới thử motion deblurring). Kết luận này chỉ cho GoPro/deblurring, không khái quát sang denoising hay dataset khác.

### 20. "Transformer có cần thiết không?" — bạn kết luận gì?

Trên GoPro, **không quyết định**: NAFNet (CNN không attention, không hàm kích hoạt) hơn Restormer. Và phần lớn khoảng cách liên quan tới việc model có dùng **thống kê cục bộ lúc test** (TLC cho NAFNet +0.549 dB; tile cho Restormer +0.723 dB; NAFNet không TLC + tile 384 ≈ NAFNet + TLC). Đây là quan sát tương quan, chưa phải kết luận nhân quả.

### 21. Phần denoising làm đến đâu? Vì sao Restormer hơn DRUNet nhưng thua NAFNet ở deblurring?

Denoising chỉ ở mức **đánh giá checkpoint công bố** (không train): Gaussian màu σ = 15/25/50 trên CBSD68, Kodak24, McMaster, Urban100. Restormer blind/non-blind khớp Bảng 5 của paper trong ±0.005 dB; script gốc cho ảnh giống hệt wrapper (440/440). So với DRUNet (cùng ảnh nhiễu, DRUNet còn được cho đúng σ), Restormer hơn +0.08 (CBSD68) đến +0.40 dB (Urban100 σ = 50), thắng 626/630 cặp ảnh–σ, nhưng chậm 4–6× và tốn VRAM 7–10× ở fp32 (`docs/13`).
Không mâu thuẫn với P1: DRUNet (2020) là CNN đời cũ hơn, NAFNet (2022) mới hơn Restormer; NAFNet không có checkpoint Gaussian màu nên không so trực tiếp được. Kết luận đúng là: lợi thế kiến trúc phụ thuộc nhiệm vụ và đối thủ; Transformer không tự động thắng. Lợi thế lớn nhất ở Urban100 (cấu trúc lặp, ảnh lớn) hợp với giả thuyết attention toàn cục theo kênh tận dụng ngữ cảnh xa, nhưng nhóm chưa kiểm chứng bằng ablation.

### 22. Hạn chế lớn nhất của công trình là gì?

(1) Không train được model đầy đủ nên không tự kiểm chứng được tác dụng của progressive learning và của MDTA/GDFN ở quy mô paper; (2) ablation chỉ có model nhỏ, 20k iter, 1–2 seed, nên phát hiện được tác động ≳ 0.26 dB; (3) cơ chế của hiện tượng tile mới là giả thuyết; (4) thời gian đo trên GPU laptop dùng chung chỉ là ước lượng; (5) denoising chỉ đánh giá checkpoint (một seed nhiễu, một baseline, không train). Danh sách đầy đủ: `report/report.md`, mục 10.

### 23. Nếu có thêm thời gian, nhóm sẽ làm gì tiếp?

(a) Đo trực tiếp độ lệch thống kê toàn cục theo kênh giữa patch train và ảnh đầy đủ (đầu ra pooling, ma trận attention), và thử TLC cho Restormer — đây là cách kiểm chứng giả thuyết tile; (b) seed thứ ba cho E11 và seed thứ hai cho E12–E14 để siết noise floor; (c) E12 với `norm='ortho'`; (d) độ nhạy với learning rate (E15); (e) denoising với nhiều seed nhiễu, nhiễu thật (SIDD) và baseline mới hơn DRUNet.
