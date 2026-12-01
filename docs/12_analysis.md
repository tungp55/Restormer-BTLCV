# 12. Phân tích kết quả (P4): ảnh minh hoạ, lỗi của tile, phổ tần số, accuracy–complexity, giải thích hiện tượng tile

P4 **không chạy model nào**: mọi số và hình được dựng từ các PNG output và `metrics.json` / `per_image.csv` đã có của P0-P3 (ảnh được đọc **từng ảnh một**, 1 process, RAM an toàn).
Các script phân tích nằm trong `scripts/p4_*.py` (nhỏ, có chú thích; `p4_common.py` giữ danh sách 25 run được dùng, mỗi run kèm attempt `valid=yes` và được kiểm tra lúc import).
Quy ước log/attempt: [00](00_logging.md). Vì không có suy luận mới nên **không có attempt mới trong `results/experiments.csv`** (xem 12.7).

| Việc | Script | Đầu ra |
|---|---|---|
| 1. Ảnh minh hoạ định tính (5 ảnh chọn theo luật) | `scripts/p4_qualitative.py` | `results/figures/P4_qual_*.png`, `results/P4_qualitative_selection.csv` |
| 2. Phân tích 57 ảnh mà tile 384 thua full-frame | `scripts/p4_tile_failure.py` | `results/figures/P4_tile_failure_stats.png`, `P4_tile_loss_maps.png`, `results/P4_tile_failure_{features,summary,sequences,worst,cells}.csv` |
| 3. Phổ tần số output vs GT (liên quan E12) | `scripts/p4_spectrum.py` | `results/figures/P4_spectrum.png`, `results/P4_spectrum_{radial,bands}.csv` (112 ảnh) và `*_1111.csv` (4 model lớn, 1111 ảnh) |
| 4. Accuracy–complexity | `scripts/p4_complexity.py` | `results/figures/P4_accuracy_complexity.png`, `results/P4_accuracy_complexity.{csv,md}` |
| 5. Giải thích hiện tượng tile | (không có script, tổng hợp từ E05, E08, E08b, E09, E10, E11c và 2, 3) | mục 12.6 |

## 12.1. Lệnh chạy

```bash
cd ~/DiHoc/CV/BTL
free -h                                   # máy 14 GB RAM; các script P4 dùng < 1 GB, 1 process, không GPU
R="conda run --no-capture-output -n restormer"

$R python scripts/p4_common.py            # kiểm tra 25 run (valid=yes, có thư mục PNG)
$R python scripts/p4_qualitative.py       # ~30 s: 5 hình định tính
$R python scripts/p4_tile_failure.py      # ~6-8 phút: 1111 ảnh x (input, GT, E04, E09); --from-csv: chỉ tính lại bảng/hình từ CSV đã lưu
$R python scripts/p4_spectrum.py --all1111   # ~1,5 phút (112 ảnh, 16 output) + ~12 phút (1111 ảnh, 4 model lớn); bỏ --all1111 nếu chỉ cần 112 ảnh
$R python scripts/p4_complexity.py        # vài giây (chỉ đọc metrics.json)
```

Hình để nhỏ (PNG, 100-960 KB mỗi hình; tổng 5,3 MB). Vì `.gitignore` có `*.png`, đã thêm ngoại lệ `!results/figures/*.png` (như đã làm với `!results/*.png` ở E05).

## 12.2. Hình định tính trên GoPro test (1111 ảnh, giao thức E04/E06/E07/E09)

Mỗi hình có 4 hàng: ảnh cả khung (PSNR từng model trong tiêu đề, khung vàng = vùng phóng to), **crop 192×192 ở độ phân giải gốc** (PSNR của riêng crop), **bản đồ sai số** `|output − GT|` (trung bình 3 kênh) của cả ảnh, và của crop.
**Mọi bản đồ sai số trong cùng một hình dùng chung một thang màu** (vmax = phân vị 99,5 của sai số bốn output đã khôi phục; ảnh mờ gốc bị bão hoà); vmax khác nhau giữa các hình (0.076-0.358) nên chỉ so sánh trong một hình.
Cột: ảnh mờ, GT, Restormer full-frame (E04), Restormer tile 384/64 (E09), MPRNet (E06), NAFNet + TLC (E07).
Crop được chọn theo luật, không chọn tay: cửa sổ 192×192 mà bốn output **khác nhau nhiều nhất** (độ lệch chuẩn theo pixel giữa 4 output, lọc box, argmax trên lưới 16 px).

**Luật chọn ảnh** (từ `per_image.csv`, `results/P4_qualitative_selection.csv`):

| Luật | Ảnh | Input | Restormer full | Restormer tile 384 | MPRNet | NAFNet + TLC |
|---|---|---|---|---|---|---|
| `best_gain`: Restormer full-frame (E04) tăng PSNR nhiều nhất so với ảnh mờ | `GOPR0881_11_01-000229` | 22.64 | 35.91 (+13.27) | 36.15 | 35.03 | 36.23 |
| `typical`: phân vị hạng của [gain E04 so với input, tile − full] gần 50% nhất (trung vị: +7.40 dB, +0.48 dB) | `GOPR0385_11_01-003062` | 28.07 | 35.51 (+7.44) | 36.01 (+0.50) | 35.21 | 35.98 |
| `hardest`: PSNR trung bình thấp nhất của 4 output (cũng là ảnh MPRNet kém hơn input) | `GOPR0384_11_05-004081` | 21.58 | 27.60 | 23.12 | **21.05** | 24.30 |
| `worst_tile_loss`: tile 384 − full-frame âm nhất | `GOPR0384_11_00-000086` | 25.84 | 34.75 | **28.51 (−6.24)** | 34.43 | 26.63 |
| `best_tile_gain`: tile 384 − full-frame dương nhất | `GOPR0854_11_00-000080` | 22.46 | **25.37** | 31.60 (+6.23) | **25.50** | 32.26 |

Đơn vị dB. In đậm: các điểm bất thường được bàn bên dưới.

### Hình 1. Ảnh có gain lớn nhất: `GOPR0881_11_01-000229`

![Hình 1: best_gain](../results/figures/P4_qual_best_gain.png)

*Ảnh mờ mạnh (22.64 dB) được cả bốn output khôi phục lên 35.0-36.2 dB; crop (x=176, y=368) là cây và biển hiệu.* Gain +13.27 dB lớn vì **đầu vào rất mờ** chứ không vì model đặc biệt tốt ở ảnh này: xếp hạng theo "gain so với input" chủ yếu chọn ra ảnh mờ nhất.
Bản đồ sai số của các output chỉ còn ở cạnh mảnh (biển hiệu, cành lá); chênh lệch giữa các model nhỏ (≤ 1.2 dB cả ảnh): NAFNet + TLC (36.23) ≈ Restormer tile 384 (36.15) > Restormer full-frame (35.91) > MPRNet (35.03).

### Hình 2. Ảnh điển hình: `GOPR0385_11_01-003062`

![Hình 2: typical](../results/figures/P4_qual_typical.png)

*Ảnh có gain và chênh tile − full gần trung vị của toàn tập (+7.44 dB và +0.50 dB so với trung vị +7.40 / +0.48).* Cả ba model lấy lại được các sọc graffiti trong crop (x=1040, y=64) nhưng còn nhoè ở chi tiết nhỏ; sai số còn lại tập trung ở cạnh và vùng chi tiết dày.
Thứ tự điển hình của toàn tập xuất hiện ở đây: tile 384 và NAFNet + TLC cùng 29.88 dB trên crop, Restormer full-frame 29.40, MPRNet 28.90. Khác biệt về mặt thị giác nhỏ; chênh vài phần mười dB chỉ thấy rõ khi tính số.

### Hình 3. Ảnh khó nhất: `GOPR0384_11_05-004081`

![Hình 3: hardest](../results/figures/P4_qual_hardest.png)

*Đây là ảnh thấp nhất của E03, E06, E07 và là ảnh duy nhất MPRNet kém hơn input (21.05 < 21.58).* Cảnh đông người, mờ mạnh; ở crop (x=96, y=144) **ba trong bốn output không tốt hơn ảnh mờ** (14.6-16.5 dB so với 17.2 dB của input) và vẫn còn sai số lớn ở mọi cạnh; chỉ Restormer full-frame giảm sai số rõ (22.45 dB trên crop).
Giả thuyết (chưa kiểm chứng; đã nêu ở [09](09_baselines_gopro.md)): GT và ảnh mờ **lệch căn chỉnh dưới pixel/vài pixel** ở ảnh này nên không model nào đạt PSNR cao, và model nào "giữ" cấu trúc theo ảnh mờ (full-frame) bị phạt ít hơn. Tile 384 thua full-frame ở ảnh này −4.48 dB.

### Hình 4. Tile thua nhiều nhất: `GOPR0384_11_00-000086`

![Hình 4: worst_tile_loss](../results/figures/P4_qual_worst_tile_loss.png)

*Full-frame Restormer 34.75 dB, tile 384 chỉ 28.51 dB (−6.24 dB), NAFNet + TLC 26.63 dB, MPRNet full-frame 34.43 dB.* Sai khác tập trung ở **một vùng**: mặt tiền toà nhà ở góc trái (crop x=80, y=224: 30.23 dB full-frame nhưng 20.58 dB tile và 19.47 dB NAFNet + TLC; 31.44 dB MPRNet), còn phần còn lại của ảnh gần như bằng nhau.
Hai model chỉ thấy ngữ cảnh cục bộ (tile 384, TLC 384 px) thua cùng kiểu, hai model có pooling toàn ảnh (Restormer full-frame, MPRNet) thì không: **phù hợp** với giả thuyết "ảnh/vùng này cần ngữ cảnh toàn cục", chưa chứng minh (xem 12.3).

### Hình 5. Tile hơn nhiều nhất: `GOPR0854_11_00-000080`

![Hình 5: best_tile_gain](../results/figures/P4_qual_best_tile_gain.png)

*Full-frame Restormer chỉ lên 25.37 dB (+2.9 dB so với input 22.46), MPRNet 25.50, trong khi tile 384 đạt 31.60 và NAFNet + TLC 32.26.* Ở crop (x=1088, y=368: lá khô và vỉa hè) output full-frame của Restormer và MPRNet **gần như không bớt mờ** (18.55 / 18.79 dB so với 18.70 dB của input), còn tile 384 và NAFNet + TLC khôi phục chi tiết (27.64 / 27.57 dB).
Đây là minh hoạ rõ nhất của cơ chế ở mục 12.6: hai model dùng thống kê **toàn ảnh** đều "khôi phục thiếu" ở ảnh này và hai cách dùng thống kê **cục bộ** (tile; TLC) cùng sửa được. Mới chỉ là một ảnh.

## 12.3. Phân tích lỗi: 57 ảnh mà tile 384/64 (E09) thua full-frame (E04)

**Thiết lập.** 1111 ảnh, mỗi ảnh đọc input, GT, output E04 và output E09 và tính các thống kê rẻ tiền (định nghĩa đầy đủ trong docstring của `scripts/p4_tile_failure.py`): độ mờ của input (`blur_ratio` = gradient trung bình của input / của GT; `input_psnr`),
lượng chi tiết (`gt_grad`), vùng phẳng/tối, độ không đồng nhất giữa các "ô" (4 cột cửa sổ × 2 nửa, `win_grad_cv`), vị trí của phần sai số tăng thêm (so với đường nối, so với ô tệ nhất), thành phần tần số thấp và lệch trung bình. Các đặc trưng ban đầu (độ mờ, độ sáng, vùng phẳng/tối, không đồng nhất giữa các ô, thành phần tần số thấp, lệch trung bình) chọn **trước khi xem kết quả**; phân tích theo ô / theo đường nối, độ sắc ở ô tệ nhất và so sánh giữa các model được **thêm sau khi đã thấy kết quả đầu**.
Kiểm định Mann-Whitney / Spearman **không hiệu chỉnh** cho số đặc trưng; đây là phân tích thăm dò.

![Hình 6: thống kê lỗi tile](../results/figures/P4_tile_failure_stats.png)

*Hình 6. (a) tỷ lệ ảnh tile thua theo sequence; (b) phân bố gain từng ảnh (log); (c) gain theo độ mờ input; (d) tỷ lệ ảnh thua theo nhóm độ mờ; (e) gain trung bình của tile theo vùng ảnh (xanh: tile tốt hơn); (f) phần sai số tăng thêm nằm trong vùng đường nối và trong một ô duy nhất.*

**Trước hết: "57 ảnh thua" gồm hai nhóm rất khác nhau.** Chỉ **8/57 ảnh thua hơn 1 dB** và 20/57 thua hơn 0.25 dB; trung vị mức thua là **−0.13 dB** (37/57 ảnh thua dưới 0.25 dB, tức cỡ nhiễu). Theo sequence (`results/P4_tile_failure_sequences.csv`):

| Sequence | Ảnh thua / tổng | Gain trung bình (dB) | Thua nhiều nhất (dB) | Số ảnh thua > 1 dB |
|---|---|---|---|---|
| GOPR0384_11_00 | 11/100 | +0.36 | **−6.24** | 4 |
| GOPR0384_11_05 | 3/100 | +0.24 | −4.48 | 1 |
| GOPR0385_11_01 | 3/100 | +0.29 | −0.46 | 0 |
| **GOPR0396_11_00** | **29/100** | +0.08 | −0.75 | 0 |
| GOPR0410_11_00 | 2/134 | +1.18 | −2.12 | 1 |
| GOPR0854_11_00 | 3/100 | +1.46 | −2.06 | 1 |
| GOPR0862_11_00 | 1/77 | +1.22 | −4.20 | 1 |
| GOPR0868 / 0869 / 0871 / 0881 | 1 / 0 / 1 / 3 (/100 mỗi sequence) | +0.49 / +0.90 / +0.48 / +1.22 | −0.02 / +0.01 / −0.75 / −0.99 | 0 |

- **Về số lượng** phần lớn ảnh thua (29/57) nằm ở `GOPR0396_11_00`, một sequence mà tile chỉ hơn +0.08 dB trung bình và mức thua tối đa −0.75 dB; **về mức độ** các ảnh thua lớn (−6.24, −5.25, −4.48, −2.27, −1.65) nằm ở `GOPR0384` (và thêm −4.20 ở `GOPR0862`, −2.12 ở `GOPR0410`, −2.06 ở `GOPR0854`).
  Câu "thua tập trung ở GOPR0384" đúng cho các ca thua lớn, không đúng cho số lượng.
- **Cái chung #1 (rõ nhất, chắc nhất): ảnh thua là ảnh gần như không mờ**, nên không có gì để sửa. Trung vị `blur_ratio` 0.83 (nhóm thua) so với 0.57 (nhóm còn lại; AUC 0.87), `input_psnr` 31.8 so với 25.3 dB (AUC 0.84), và full-frame đã đạt PSNR cao (35.8 so với 32.7 dB). Gain của tile **giảm đơn điệu theo độ nhẹ của mờ**:

  | `blur_ratio` (1 = input gần như sắc như GT) | < 0.45 | 0.45-0.55 | 0.55-0.65 | 0.65-0.75 | 0.75-0.85 | > 0.85 |
  |---|---|---|---|---|---|---|
  | số ảnh | 172 | 323 | 274 | 192 | 123 | 27 |
  | gain trung bình của tile (dB) | +1.02 | +1.00 | +0.76 | +0.44 | +0.13 | **−0.14** |
  | % ảnh tile thua | 1% | 1% | 3% | 3% | 13% | **85%** |

  Theo `input_psnr`: ≥ 33 dB (24 ảnh) tile thua ở 71% ảnh; 30-33 dB (89 ảnh) 19%; < 27 dB chỉ 1-2%. Spearman(`blur_ratio`, gain) = −0.46, Spearman(`input_psnr`, gain) = −0.38.
  Diễn giải (giả thuyết): khi ảnh gần sắc, cái lợi của "thống kê về cỡ lúc train" không còn đáng kể, còn cái giá cố định của tile (biên cửa sổ chỉ thấy ngữ cảnh phản chiếu, mất ngữ cảnh ngoài cửa sổ; E08b: −1.4 đến −2.4 dB sát đường nối nếu không chồng lấn) thì còn.
- **Các đặc trưng còn lại yếu hoặc ngược trực giác:** nhóm thua có **ít** vùng phẳng hơn (`gt_flat` 0.38 so với 0.56), nhiều gradient hơn (`gt_grad` 0.031 so với 0.018) và đồng nhất hơn giữa các ô (`win_grad_cv` 0.18 so với 0.29); các đặc trưng này tương quan với độ mờ nên không tách riêng được. Độ sáng trung bình và tỷ lệ vùng tối không khác có ý nghĩa (p = 0.34 và 0.09).
  **Không có dấu hiệu lệch màu/độ sáng toàn cục:** thành phần tần số thấp chiếm ~1.1% MSE ở cả hai cách suy luận, lệch trung bình theo kênh |bias| ~0.0004 (thang 0-1) ở cả hai, và ở ô tệ nhất của 8 ảnh thua nhiều nhất độ sáng trung bình tile − full chỉ −0.0011 đến +0.0021.
- **Các ca thua lớn (> 1 dB, 8 ảnh) là sai số cấu trúc ở một vùng**, không phải ở đường nối: trung vị 64% sai số tăng thêm nằm trong **một** ô trong 8 ô (đều = 12.5%) và chỉ 24% nằm trong dải ±16 px quanh biên cửa sổ (dải này chiếm 28% diện tích), nên đường nối không phải nguồn chính. Ở ô đó tile hơi mờ hơn:
  gradient của output / gradient của GT là 0.79-0.91 (tile) so với 0.84-0.92 (full-frame). Hình 7 cho thấy vùng thua kết thúc **đúng ở biên cửa sổ** (đường chấm trắng), tức một cửa sổ cụ thể cho kết quả xấu chứ không phải toàn ảnh.
- **Ô tệ nhất phụ thuộc vào cảnh, không phải quy luật của khung hình.** 39/57 ảnh thua có ô tệ nhất ở cột trái (ô 0 và 4), nhưng đó là hai sequence liên tiếp (19/29 ảnh của `GOPR0396_11_00` đều ở ô 4 và 9/11 của `GOPR0384_11_00` ở ô 0, các khung hình liền nhau cùng cảnh), nên không kết luận "cửa sổ đầu tiên luôn tệ".
  Ngược lại gain trung bình của tile **lớn hơn ở hai cột ngoài cùng (+0.78 / +0.85 dB nửa trên, +1.02 / +1.00 dB nửa dưới) so với hai cột giữa (+0.28 / +0.43 và +0.49 / +0.53)**, ở panel (e) Hình 6; tương ứng với việc cột giữa chứa các biên cửa sổ và vùng trộn (E08b: thiệt hại sát biên); đây là quan sát, cơ chế chưa kiểm tra.
- **Các ca thua lớn chung giữa các model chỉ nhìn cục bộ:** trong 8 ảnh thua nhiều nhất, NAFNet + TLC (pooling cục bộ 384 px) cũng thấp hơn Restormer full-frame ở 6/8 ảnh, và MPRNet full-frame (pooling toàn ảnh) cao hơn Restormer tile 384 ở 7/8 ảnh. Trên 112 ảnh, gain theo ảnh của tile tương quan mạnh giữa các model (Spearman 0.90 Restormer–NAFNet không TLC, 0.80 Restormer–MPRNet, 0.80 NAFNet–MPRNet):
  ảnh nào được lợi/hại từ cửa sổ nhỏ là **tính chất của ảnh** chứ không riêng Restormer.

![Hình 7: bản đồ sai số tile − full-frame cho 4 ảnh thua nhiều nhất](../results/figures/P4_tile_loss_maps.png)

*Hình 7. Hàng trên: output full-frame; hàng dưới: `|tile − GT| − |full − GT|` (đỏ: tile tệ hơn, xanh: tile tốt hơn; cùng thang ±0.08 cho cả 4 ảnh), đường chấm trắng = biên các cửa sổ 384 (x = 0, 320, 640, 896; y = 0, 320, 336 và +384). Từ trái sang: `GOPR0384_11_00-000086` (−6.24 dB), `…-000048` (−5.25), `GOPR0384_11_05-004081` (−4.48), `GOPR0862_11_00-000030` (−4.20).*
Ba ảnh `GOPR0384` thua trong cửa sổ đầu tiên (x < 384) ở vùng nhiều cạnh; ảnh `GOPR0862` thua trong một khối chữ nhật ở giữa-phải rồi kết thúc ở biên cửa sổ, còn phần cây phía trái tile lại tốt hơn (xanh). Sai số tăng thêm là sai số theo cạnh/cấu trúc chứ không phải dải màu, và gắn với cửa sổ, không phải với đường nối.

**Tóm tắt phần lỗi (đã chứng kiến vs giả thuyết):**

| Điều | Mức |
|---|---|
| 57 ảnh thua = 5.1%; 37/57 thua ≤ 0.25 dB (cỡ nhiễu), chỉ 8 ảnh thua > 1 dB | đo trực tiếp |
| Gain giảm đơn điệu theo độ nhẹ của mờ; ≥ 85% ảnh gần-sắc bị thua | đo trực tiếp (thăm dò, không hiệu chỉnh p) |
| Thua lớn là sai số cấu trúc trong một cửa sổ, không phải đường nối, không phải lệch màu/độ sáng | đo trực tiếp trên 8 ảnh (chưa khái quát) |
| Mọi model chỉ nhìn cục bộ (tile, TLC) thua cùng ảnh; model toàn ảnh thì không (6/8, 7/8) | quan sát trên 8 ảnh |
| Nguyên nhân là "cảnh cần ngữ cảnh toàn cục hơn thống kê cục bộ" | **giả thuyết**, không có thí nghiệm can thiệp |
| `GOPR0384_11_05-004081`: GT lệch căn chỉnh so với input | **giả thuyết** (chưa đo) |

## 12.4. Phân tích tần số: output vs GT

**Thiết lập (`scripts/p4_spectrum.py`).** Trên **luma** (BT.601) của mỗi ảnh, tần số `f = sqrt(fx² + fy²)` tính bằng chu kỳ/pixel (0.5 = Nyquist theo trục). Ba đại lượng:

- **Sai số theo dải** (Parseval): FFT không cửa sổ của `e = output − GT`, cộng `|F|²/N²` theo 5 dải bước sóng: > 32 px, 16-32, 8-16, 4-8, < 4 px (f < 1/32, ..., ≥ 1/4). Tổng 5 dải = MSE của luma (đã kiểm tra bằng `assert`); "gộp" = trung bình MSE từng dải trên các ảnh (bị chi phối bởi ảnh khó, như MSE chứ không như PSNR trung bình, nên PSNR gộp khác bảng chính).
- **Tỷ lệ công suất** `P_out(f) / P_GT(f)` (cửa sổ Hann 2-D, trung bình theo vòng tròn bán kính f): < 1 = output ít năng lượng hơn GT ở tần số đó (vẫn mờ / chưa tái tạo), > 1 = nhiều hơn (ringing, nhiễu, sắc nét quá mức).
- **Sai số còn lại so với ảnh mờ:** công suất sai số của model / của ảnh mờ gốc, theo f.

**Tập ảnh:** 112 ảnh (tập con E05), vì chỉ ở đó có đủ output của model nhỏ P3 và E10; kiểm tra độ vững trên 1111 ảnh cho 4 model lớn (Restormer full-frame, tile 384, MPRNet, NAFNet + TLC).

![Hình 8: phổ tần số](../results/figures/P4_spectrum.png)

*Hình 8. Hàng trên: model lớn; hàng dưới: model nhỏ P3 (20k iter). (a, d) tỷ lệ công suất output / GT. (b, e) phần sai số của ảnh mờ còn lại sau khôi phục (thang log). (c) thay đổi sai số mỗi dải khi dùng tile 384 so với full-frame (%). (f) sai số mỗi dải của E12/E13/E14 chia cho trung bình hai seed E11; hai chấm xám là hai seed (khoảng giữa chúng là noise).*

**Sai số theo dải (MSE luma × 10⁴, 112 ảnh; `results/P4_spectrum_bands.csv`):**

| Model | > 32 px | 16-32 | 8-16 | 4-8 | < 4 px | Tổng | PSNR gộp |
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

### Câu hỏi 1: loss FFT (E12) có đổi sai số tần số cao dù PSNR không đổi?

Sai số của từng dải chia cho trung bình hai seed E11 (`full-frame`; số trong ngoặc là hai seed E11):

| | > 32 px | 16-32 | 8-16 | 4-8 | < 4 px | Tổng |
|---|---|---|---|---|---|---|
| E11 seed 100 | 1.019 | 1.022 | 1.013 | 1.016 | 1.004 | 1.015 |
| E11 seed 200 | 0.981 | 0.978 | 0.987 | 0.984 | 0.996 | 0.985 |
| **E12** | 1.027 | 1.029 | 0.996 | **0.979** | **0.982** | **0.998** |
| E13 (FFN thường) | 1.138 | 1.120 | 1.105 | 1.055 | 1.017 | 1.087 |
| E14 | 1.032 | 1.028 | 1.034 | 1.012 | 1.008 | 1.023 |

- **Tổng sai số của E12 = 0.998 × trung bình E11** (PSNR không đổi, đúng như E12 ở [11](11_training_ablation.md)). Từng dải, độ lệch của E12 so với trung bình E11 chỉ **−2.1% đến +2.9%**, cùng cỡ với chênh giữa hai seed (3.8% ở dải > 32 px, 4.4% ở 16-32 px, 3.2% ở 4-8 px, chỉ 0.8% ở < 4 px).
- **Chỉ có một dấu hiệu nhỏ, cùng chiều ở cả hai cách suy luận:** E12 có sai số **thấp hơn một chút ở hai dải mịn nhất** (4-8 px: −2.1%; < 4 px: −1.8%; ở tile 384: −3.7% và −2.2% so với trung bình seed, thấp hơn **cả hai** seed ở dải < 4 px) và **cao hơn một chút ở hai dải thô nhất** (+2.7% / +2.9%; tile: +4.5% / +4.1%, cao hơn cả hai seed). Công suất output/GT ở f ≥ 0.25 là 0.237 (E12) so với 0.221 / 0.226 (hai seed E11), và 0.238 so với 0.223 / 0.229 ở tile 384, tức E12 giữ nhiều hơn khoảng 4-7% năng lượng tần số cao nhất.
- **"Nằm ngoài khoảng hai seed" không có sức nặng:** với n = 2, nếu một run mới có cùng phân phối với hai seed thì xác suất nó rơi ngoài khoảng của hai seed là 2/3; các chênh lệch của E12 (0.5-2% ngoài khoảng seed) vì vậy không phải bằng chứng.
- **Kết luận (thận trọng):** loss FFT **không phân biệt được** với noise giữa seed về sai số tần số cao theo nghĩa PSNR/MSE; có một **gợi ý** dịch chuyển 2-4% sai số từ dải mịn sang dải thô, nhưng chỉ có **1 run E12** và **2 seed E11** (1 bậc tự do), và đánh giá full-frame / tile dùng chung một checkpoint nên không phải bằng chứng độc lập. Ở cả hai trường hợp tổng sai số không đổi, nên giả thuyết "loss tần số giúp khôi phục cạnh" vẫn **không được ủng hộ** (số hạng FFT chiếm 5-6× L1 theo [11](11_training_ablation.md), nên đây không phải "FFT quá yếu" mà là hiệu ứng ròng gần 0).

E13 (FFN thường, −0.33 dB) kém ở **mọi dải** (+13.8% ở > 32 px đến +1.7% ở < 4 px), nhiều nhất ở tần số thấp-trung; E14 trong khoảng noise (+0.8% đến +3.4%).

### Câu hỏi 2: tiling có đổi phổ không?

- **Phổ gần như không đổi, nhưng sai số giảm ở mọi dải.** Tỷ lệ công suất output/GT ở f ∈ [0.1, 0.25) là 0.836 (full-frame) và 0.844 (tile 384) và ở f ≥ 0.25 là 0.418 và 0.421: tile **không** thêm đáng kể chi tiết tần số cao. Nhưng MSE theo dải giảm ở cả 5 dải (Restormer, 112 ảnh): −10.8% (> 32 px), −7.1%, −12.7%, **−18.2% (4-8 px)**, −7.3% (< 4 px); tổng −12.8%.
  Cùng mẫu ở NAFNet không TLC (−7.8 / −6.4 / −10.7 / −14.5 / −5.2%), MPRNet (−13.9 / −15.7 / −15.6 / −15.0 / −6.0%) và model nhỏ E11 seed 100 (−13.7 / −17.4 / −13.8 / −6.5 / −1.8%; model nhỏ gần như không có gì ở < 4 px).
- **Trên 1111 ảnh (Restormer, MSE gộp):** −21.5% / −20.5% / −21.5% / −20.2% / −7.6% cho 5 dải, tổng −17.9% (full-frame 5.82 → tile 4.78; `results/P4_spectrum_bands_1111.csv`); gộp trên 1111 ảnh lớn hơn 112 ảnh vì MSE gộp bị chi phối bởi các ảnh mờ nặng được lợi nhiều.
- **Diễn giải:** gain của tile không phải là thêm chi tiết tần số cao nhất (dải < 4 px giảm ít nhất: 2-7%) mà là **giảm sai số ở cạnh và kết cấu cỡ 4-32 px** (dải giảm nhiều nhất là 4-8 px ở Restormer và NAFNet, 16-32 px ở MPRNet và model nhỏ). Dải > 32 px (màu, độ sáng, gradient chậm) chỉ chiếm 7% MSE của Restormer full-frame nên không thể giải thích 12.8%; điều này **không ủng hộ** cách giải thích "tile sửa lệch màu/độ sáng" (xem thêm 12.3, bias trung bình ~0.0004).
  Giả thuyết: giống một sai lệch về **cường độ khôi phục** (mức khử mờ) theo cạnh hơn là sai lệch DC; gắn với Hình 5 (full-frame Restormer/MPRNet gần như không khử mờ ở ảnh đó).
- **So sánh model (112 ảnh):** NAFNet + TLC có sai số thấp hơn Restormer tile 384 ở ba dải thô (−9.0%, −10.2%, −6.6%), ngang ở 4-8 px (+1.0%) và cao hơn ở < 4 px (+3.4%). MPRNet cao hơn Restormer full-frame ở cả 5 dải (+20%, +37%, +26%, +8.5%, +1.8%).
- Mọi model đều mất phần lớn năng lượng GT ở tần số cao (output/GT ≈ 0.25 ở Nyquist cho model lớn; model nhỏ 0.15-0.25): một phần là nhiễu/nén ở GT mà model L1/MSE không thể dự đoán. Chênh giữa các model lớn ở phần này (0.408-0.421 ở f ≥ 0.25) nhỏ.

## 12.5. Accuracy–complexity

Chỉ dùng số đã có trong `metrics.json` (`results/P4_accuracy_complexity.{csv,md}`; `est. GFLOPs/image` là số **suy ra**: `gflops_256` × số pixel được xử lý / 256², không có trong file nào).
**Hai tập ảnh không bao giờ trộn trên cùng một trục:** hàng trên của Hình 9 (1111 ảnh), hai hàng dưới (112 ảnh; hàng cuối là model nhỏ với **trục y riêng**, 27-28 dB). PSNR trên 112 ảnh thấp hơn 1111 ảnh khoảng 0.1 dB cho cùng một model.

![Hình 9: accuracy–complexity](../results/figures/P4_accuracy_complexity.png)

*Hình 9. PSNR so với số tham số, GFLOPs @256×256 và giây/ảnh (trục x log). Màu = họ model, hình = cách suy luận (tròn full-frame, vuông tile 720/64, thoi tile 384/64, sao NAFNet có TLC). Hàng 1: 1111 ảnh. Hàng 2: 112 ảnh, model có sẵn. Hàng 3: 112 ảnh, Restormer nhỏ P3 (20k iter, trục y khác).*

**1111 ảnh:**

| Model | Suy luận | Precision | PSNR (dB) | SSIM (b) | Params (M) | GFLOPs @256² | est. GFLOPs/ảnh | s/ảnh |
|---|---|---|---|---|---|---|---|---|
| Restormer | full-frame | fp16 | 32.918 | 0.9611 | 26.13 | 154.88 | 2178 | 1.41 |
| Restormer | tile 720/64 | fp32 | 33.228 | 0.9633 | 26.13 | 154.88 | 2450 | 2.99 † |
| Restormer | tile 384/64 | fp32 | 33.641 | 0.9661 | 26.13 | 154.88 | 4182 | 4.67 |
| MPRNet | full-frame | fp16 | 32.658 | 0.9589 | 20.13 | 759.41 | 10679 | 1.87 |
| NAFNet + TLC | full-frame | fp16 | **33.710** | 0.9668 | 67.89 | 63.05 | 887 | **0.66** |

† E03 không có `s_per_image`; dùng `inference_wall_s_per_image` (cả process, gồm khởi động).

**112 ảnh (tập con E05):**

| Model | Suy luận | Precision | PSNR (dB) | SSIM (b) | Params (M) | GFLOPs @256² | est. GFLOPs/ảnh | s/ảnh |
|---|---|---|---|---|---|---|---|---|
| Restormer | full-frame | fp16 | 32.828 | 0.9602 | 26.13 | 154.88 | 2178 | 1.40 |
| Restormer | tile 720/64 | fp32 | 33.115 | 0.9618 | 26.13 | 154.88 | 2450 | 3.00 |
| Restormer | tile 384/64 | fp32 | 33.504 | 0.9642 | 26.13 | 154.88 | 4182 | 4.75 |
| MPRNet | full-frame | fp16 | 32.512 | 0.9567 | 20.13 | 759.41 | 10679 | 1.87 |
| MPRNet | tile 720/64 | fp16 | 32.812 | 0.9586 | 20.13 | 759.41 | 12014 | 2.08 |
| MPRNet | tile 384/64 | fp16 | 33.053 | 0.9606 | 20.13 | 759.41 | 20504 | 3.27 |
| NAFNet không TLC | full-frame | fp16 | 32.999 | 0.9617 | 67.89 | 63.05 | 887 | 0.54 |
| NAFNet không TLC | tile 720/64 | fp16 | 33.254 | 0.9632 | 67.89 | 63.05 | 997 | 0.53 |
| NAFNet không TLC | tile 384/64 | fp16 | 33.517 | 0.9646 | 67.89 | 63.05 | 1702 | 0.75 |
| NAFNet + TLC | full-frame | **fp32** (E07d) | 33.547 | 0.9649 | 67.89 | 63.05 | 887 | 0.83 |
| Restormer nhỏ E11 seed 100 | full-frame | fp16 | 27.322 | 0.8951 | 3.81 | 21.65 | 304 | 0.39 |
| Restormer nhỏ E11 seed 200 | full-frame | fp16 | 27.474 | 0.8971 | 3.81 | 21.65 | 304 | 0.39 |
| Restormer nhỏ E12 (+FFT) | full-frame | fp16 | 27.401 | 0.8955 | 3.81 | 21.65 | 304 | 0.39 |
| Restormer nhỏ E13 (FFN thường) | full-frame | fp16 | 27.068 | 0.8890 | 3.12 | 17.13 | 241 | 0.33 |
| Restormer nhỏ E14 (không dwconv) | full-frame | fp16 | 27.307 | 0.8943 | 3.76 | 21.01 | 295 | 0.37 |
| Restormer nhỏ E11 seed 100 | tile 384/64 | fp32 | 27.970 | 0.9033 | 3.81 | 21.65 | 585 | 1.28 |
| Restormer nhỏ E11 seed 200 | tile 384/64 | fp32 | 28.177 | 0.9061 | 3.81 | 21.65 | 585 | 1.28 |
| Restormer nhỏ E12 (+FFT) | tile 384/64 | fp32 | 28.107 | 0.9045 | 3.81 | 21.65 | 585 | 1.28 |
| Restormer nhỏ E13 (FFN thường) | tile 384/64 | fp32 | 27.591 | 0.8960 | 3.12 | 17.13 | 463 | 0.98 |
| Restormer nhỏ E14 (không dwconv) | tile 384/64 | fp32 | 27.944 | 0.9023 | 3.76 | 21.01 | 567 | 1.17 |

**Nhận xét:**

- **NAFNet + TLC nằm trên biên Pareto ở cả ba trục trừ số tham số:** PSNR cao nhất (33.710), ít GFLOPs nhất (63 so với 155 và 759) và nhanh nhất (0,66 s) trong ba model, nhưng nhiều tham số nhất (67.9 M, gấp 2,6× Restormer). **Số tham số không dự đoán được tốc độ/FLOPs:** MPRNet ít tham số nhất (20.1 M) nhưng nhiều FLOPs nhất (4,9× Restormer) và chậm nhất (1,87 s), tuy chỉ chậm hơn Restormer 1,3×.
- **Tile 384 đổi thời gian lấy PSNR:** Restormer 1111 ảnh +0.723 dB (32.918 → 33.641) với 3,3× thời gian (1,41 → 4,67 s; lẫn khác biệt fp16 so với fp32, chưa đo tile 384 fp16) và 1,9× số FLOPs/ảnh ước lượng (2178 → 4182), nhưng VRAM giảm (4,2 → 1,4 GiB, theo [10](10_tile_ablation.md)). Trong nhóm 112 ảnh NAFNet (không TLC) tile 384 chỉ chậm hơn full-frame 1,4× (0,54 → 0,75 s) vì mô hình đã nhanh.
- **Cùng PSNR, khác chi phí:** trên 112 ảnh NAFNet không TLC tile 384 (33.517 dB, 0,75 s fp16) ≈ Restormer tile 384 (33.504 dB, 4,75 s fp32), gấp 6,3× về thời gian; **không nên đọc thành "NAFNet nhanh hơn 6,3×"**: precision khác nhau (fp16 so với fp32), và E05 chỉ cho thấy fp16 nhanh khoảng 1,9× ở tile 720 của Restormer. MPRNet tile 384 (33.053 dB) tốn nhiều FLOPs nhất (20 504 GFLOPs/ảnh ước lượng, gấp ~5× Restormer tile 384) và thời gian nhiều thứ hai (3,27 s, chỉ sau Restormer fp32 4,75 s).
- **Model nhỏ P3 (3,8 M):** 27.32-27.47 dB (full-frame) / 27.97-28.18 dB (tile 384) trên 112 ảnh, thấp hơn Restormer đầy đủ (32.83 dB) khoảng **5.4-5.5 dB** với số tham số / GFLOPs ít hơn 6,9× / 7,2× và nhanh hơn 3,6× (0,39 so với 1,40 s). **Không so được độ chính xác tuyệt đối:** model nhỏ chỉ train 20k iter (≈ 1/70 số mẫu của lịch train của paper, xem [11](11_training_ablation.md)) còn Restormer là checkpoint 300k iter có progressive learning; hàng cuối chỉ nên dùng để so các biến thể P3 với nhau.
- **Giới hạn:** thời gian đo trên GPU laptop dùng chung, các run khác ngày/precision, nên đọc ở mức độ lớn (sai số ~1,3×); một checkpoint mỗi model; GFLOPs @256² không phản ánh bộ nhớ và attention; "GFLOPs/ảnh" ước lượng bỏ qua biên và phần ma trận attention C×C.

## 12.6. Giải thích hiện tượng tile (tổng hợp E05, E08, E08b, E09, E10 và P4)

**Hiện tượng.** Cùng trọng số, đổi cách suy luận từ full-frame (1280×720 một lần) sang tile 384/64 làm PSNR trên GoPro tăng +0.723 dB (E09, 1111 ảnh), nhưng đây là cải thiện lúc test, không phải model tốt hơn: số so với paper vẫn là full-frame (E04: 32.918 dB).

**Những gì đã được chứng minh bằng thí nghiệm (đo trực tiếp):**

| # | Quan sát | Bằng chứng |
|---|---|---|
| 1 | Gain có thật, hệ thống và **không phải do precision** | E09: +0.723 dB (CI [+0.670, +0.776]), tốt hơn ở 94,9% ảnh, 11/11 sequence; +0.728 dB trên 999 ảnh không dùng để chọn tile 384. fp16 = fp32 tới 0.0005 dB (E05, tile 720) |
| 2 | **Cửa sổ nhỏ hơn thì tốt hơn rồi bão hoà** (full-frame 32.83, 720: 33.12, 512: 33.42, 384: 33.50 ≈ 256: 33.49) | E05 (112 ảnh) |
| 3 | **Cửa sổ nhỏ chiếm 50-75% gain** (không phải trung bình/ensemble ở vùng chồng): tile **rời nhau** vẫn hơn full-frame +0.34 / +0.47 / +0.40 / +0.21 dB (256 / 384 / 512 / 720) | E08b |
| 4 | **Vùng chồng chủ yếu vá thiệt hại ở đường nối** (không phải ensemble): sát đường nối (0-8 px) tile rời mất 1.4-2.4 dB, overlap thu hồi; xa ≥ 64 px rời nhau = overlap (+0.66 vs +0.56 dB ở tile 384) | E08b, phân tích theo khoảng cách (`results/P2_E08b_seam_profile.csv`) |
| 5 | Gain ở **phần trong cửa sổ tăng đều khi cửa sổ nhỏ lại** (720: +0.20, 512: +0.53, 384: +0.66, 256: +0.83 dB); tổng gain bão hoà ở 256-384 vì số đường nối tăng | E08b |
| 6 | **Không riêng Restormer**: NAFNet không TLC +0.519 dB, MPRNet +0.541 dB ở tile 384 (Restormer +0.676); ở tile 720: +0.256 / +0.300 (+0.287). Cả ba đều có phép pooling toàn cục theo kênh (MDTA, SCA của NAFNet, `CALayer` của MPRNet) | E10 |
| 7 | **TLC ≈ tile 384**: NAFNet không TLC + tile 384 − NAFNet + TLC = −0.030 dB; bản thân TLC +0.549 dB | E07c, E10 |
| 8 | Xuất hiện cả ở **model nhỏ train từ đầu trên patch 128** (+0.52 đến +0.71 dB ở tile 384 cho 5 model P3) | E11c |
| 9 | **Gain phụ thuộc mức độ mờ**: +1.0 dB (mờ nặng) → +0.13 dB → −0.14 dB (gần sắc); 85% ảnh gần sắc bị thua; ca cực đoan: full-frame Restormer/MPRNet gần như không khử mờ ở `GOPR0854_11_00-000080` (25.4 / 25.5 dB so với 22.5 dB input) còn tile/TLC đạt 31.6 / 32.3 dB | P4, mục 12.2-12.3 |
| 10 | **Ảnh nào được lợi từ cửa sổ nhỏ là tính chất của ảnh**, chung giữa các model (Spearman 0.80-0.90 giữa gain của ba model) | P4, mục 12.3 |
| 11 | Tile giảm sai số ở **mọi dải bước sóng**, nhiều nhất ở 4-8 px, **gần như không đổi phổ công suất**; không phải lệch màu/độ sáng toàn cục (dải > 32 px chỉ 7% MSE, bias ~0.0004) | P4, mục 12.4, 12.3 |
| 12 | Các ca tile thua (5.1%) chủ yếu là ảnh gần sắc (37/57 thua ≤ 0.25 dB); thua lớn (8 ảnh > 1 dB) là sai số cấu trúc **trong một cửa sổ**, không phải ở đường nối | P4, mục 12.3 |

**Cơ chế được đề xuất (giả thuyết, **chưa** chứng minh trực tiếp), khớp với 12 quan sát trên:**

1. **Lệch phân phối giữa train và test của thống kê toàn cục theo kênh.** Các model có phép gom thống kê trên toàn bộ vùng đầu vào (MDTA tính attention C×C trên toàn bộ H×W, pooling toàn cục trong channel attention của NAFNet/MPRNet) được train trên patch nhỏ: Restormer 128-384 (progressive; model nhỏ của ta 128), NAFNet và MPRNet 256. Ở test full-frame 1280×720 thống kê đó lấy từ vùng lớn gấp 6 (patch 384) đến 56 (patch 128) lần
   diện tích patch, nên lệch phân phối so với lúc train. Cửa sổ nhỏ đưa thống kê về cỡ lúc train (quan sát 2, 5), TLC làm đúng việc đó cho NAFNet (7), nên là **cùng một cơ chế được sửa bằng hai cách**.
2. **Vì sao có mặt ở cả ba model và cả model nhỏ** (6, 8): vì nguồn gốc là phép gom toàn cục + train bằng patch nhỏ, không phải thiết kế riêng của MDTA. **Vì sao ảnh mờ mạnh được lợi nhiều hơn** (9): phỏng đoán, khi ảnh mờ nặng, mức khử mờ phải "hiệu chỉnh" theo ảnh và thống kê trên cả khung hình (gồm vùng sắc, vùng mờ) làm sai mức này; khi input gần sắc không còn gì để hiệu chỉnh.
3. **Vì sao tile vẫn thua ở 5.1% ảnh** (12): cửa sổ nhỏ trả giá bằng mất ngữ cảnh ngoài cửa sổ và biên cửa sổ chỉ thấy ngữ cảnh phản chiếu (3, 4); khi lợi ích hiệu chỉnh nhỏ (ảnh gần sắc), giá này thắng; ở vài cảnh phức tạp (đông người, `GOPR0384`) thống kê cục bộ của một cửa sổ không đại diện được ảnh và cửa sổ đó cho kết quả xấu (Hình 4, 7).

**Chưa kiểm chứng / còn là giả thuyết (kèm thí nghiệm đề xuất, không chạy trong P4):**

- *Không đo trực tiếp độ lệch thống kê*: chưa so thống kê kênh (đầu ra pooling, ma trận attention) của patch train với ảnh đầy đủ; thí nghiệm: ghi lại các thống kê này ở full-frame, tile và patch train.
- *Không có model "thuần cục bộ"* (không có pooling toàn cục) làm đối chứng, nên không loại trừ "model hoàn toàn cục bộ không bị".
- *Vai trò của kích thước patch train*: tile 256 ≈ 384 ≈ kích thước train, nhưng chưa thử tile nhỏ hơn (128, 192) và chưa train với patch lớn hơn / không progressive; thí nghiệm: tile 128-192 trên checkpoint có sẵn, hoặc suy luận full-frame nhưng tính thống kê MDTA trên cửa sổ (kiểu TLC cho Restormer).
- *Vì sao Restormer hơi nhạy hơn* (+0.14-0.16 dB ở tile 384 so với hai baseline, E10) và *vì sao một số cửa sổ cụ thể thất bại*: chưa có bằng chứng ngoài tương quan.
- *Các ảnh thua lớn do lệch căn chỉnh GT* (`GOPR0384_11_05-004081`): chưa đo.

**Cách báo cáo:** gain của tiling là một **hiệu chỉnh lúc suy luận** cho sự lệch giữa train (patch nhỏ) và test (ảnh lớn); phần "đã đo" là: hiệu ứng có thật và lớn (+0.72 dB), do cửa sổ nhỏ hơn, không do ensemble hay precision, không riêng Restormer, phụ thuộc vào mức mờ của ảnh;
phần "cơ chế = lệch thống kê toàn cục theo kênh" là giả thuyết phù hợp nhất với dữ liệu nhưng chưa được kiểm tra trực tiếp.

## 12.7. Giới hạn, độ tin cậy, phần không được log

- **Chọn ảnh minh hoạ theo luật cố định** (12.2), nhưng 5 ảnh vẫn chỉ là ví dụ: không dùng để suy ra tần suất. Crop chọn theo độ bất đồng giữa 4 output nên **thiên về vùng model khác nhau nhiều**, không đại diện cho toàn ảnh; PSNR trên crop không so được với PSNR cả ảnh.
- **Phân tích lỗi (12.3):** thăm dò, p-value không hiệu chỉnh; các đặc trưng tương quan với độ mờ nên không tách được tác động riêng; "ô tệ nhất" định nghĩa trên 8 ô cố định (4 cột × 2 nửa), phụ thuộc cách chia; phần nhiều ảnh thua cùng sequence nên **không độc lập** (11 sequence, các khung hình liền nhau).
- **Phổ (12.4):** chỉ luma (không tách màu); 112 ảnh cho so sánh giữa model (1111 chỉ cho 4 model lớn); E12 chỉ 1 run, E11 chỉ 2 seed, nên mọi so sánh với "noise giữa seed" chỉ có 1 bậc tự do; MSE gộp (theo Parseval) chi phối bởi ảnh khó, khác PSNR trung bình theo ảnh.
- **Accuracy–complexity (12.5):** GFLOPs @256² của Restormer là 154.9 (số paper khoảng 140: cùng bộ đếm cho cả ba model, xem [09](09_baselines_gopro.md)); thời gian khác ngày/precision; không có tile 384 ở fp16.
- **Không có suy luận mới.** Các script P4 là phân tích CPU trên PNG và CSV có sẵn, chạy trực tiếp (không qua `scripts/run.sh`), nên **không có dòng nào trong `results/experiments.csv`**; chúng tất định, chạy lại cho cùng kết quả (các lệnh ở 12.1). Chưa được log: (1) vài lần xem thử một ảnh bằng script tạm ngoài repo (ảnh ghép, bản đồ sai số) để quyết định thiết kế phân tích; (2)
  một lần chạy `p4_tile_failure.py` đầu tiên (chưa có phân tích theo ô) đã bị chạy lại và ghi đè; (3) kiểm tra PSNR tính từ ảnh float khớp `per_image.csv` (≤ 1e-5 dB trên 5 output của một ảnh). Không sửa gì trong `Restormer/` hay `baselines/`; chỉ thêm một dòng ngoại lệ trong `.gitignore` (`!results/figures/*.png`).

## 12.8. Tóm tắt

- **Ảnh định tính:** gain "lớn nhất" chủ yếu phản ánh ảnh mờ nhất; ở ảnh điển hình ba model chỉ khác nhau vài phần mười dB; ở hai thái cực của tile, **full-frame Restormer và MPRNet gần như không khử mờ** `GOPR0854_11_00-000080` (tile/TLC +6 dB) còn **tile và TLC thất bại ở một vùng** của `GOPR0384_11_00-000086` (−6.24 dB).
- **Lỗi của tile:** 57 ảnh thua (5.1%) = **ảnh gần sắc** (gain đơn điệu từ +1.0 dB xuống −0.14 dB theo độ nhẹ của mờ; 85% ảnh gần sắc bị thua), phần lớn thua cỡ nhiễu (trung vị −0.13 dB); chỉ 8 ảnh thua > 1 dB, là sai số cấu trúc trong một cửa sổ chứ không ở đường nối, không phải lệch màu/độ sáng.
- **Phổ:** tile giảm sai số ở mọi dải (−7% đến −18%, nhiều nhất ở 4-8 px) mà không đổi phổ công suất; loss FFT (E12) đổi sai số mỗi dải trong khoảng ±3%, cùng cỡ chênh giữa hai seed, với một gợi ý nhỏ (chưa kết luận) dịch 2-4% sai số từ dải mịn sang dải thô; tổng không đổi.
- **Accuracy–complexity:** NAFNet + TLC tốt nhất về PSNR/FLOPs/thời gian (33.710 dB, 63 GFLOPs, 0,66 s) nhưng nhiều tham số nhất; Restormer tile 384 đổi 3,3× thời gian lấy +0.72 dB; MPRNet nhiều FLOPs nhất, kém nhất; model nhỏ kém Restormer ~5.4 dB (20k iter).
- **Tile:** 12 quan sát đã đo (cửa sổ nhỏ, không phải ensemble, không phải precision, không riêng Restormer, phụ thuộc độ mờ, mọi dải) và một cơ chế đề xuất (lệch thống kê toàn cục theo kênh giữa train patch nhỏ và test ảnh lớn) **còn là giả thuyết**, kèm danh sách thí nghiệm kiểm chứng.
