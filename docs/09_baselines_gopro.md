# 09. Baseline trên GoPro: MPRNet và NAFNet (P1: E06, E07)

So sánh Restormer với hai model khác trên **GoPro test (1111 ảnh 1280×720)**, **cùng giao thức với E04** (full-frame, fp16 autocast, lưu PNG rồi `eval_psnr_ssim.py`; xem [08](08_eval_fullframe_and_tile_sweep.md)).
Quy ước log/attempt: [00](00_logging.md). Ghi chú chi tiết từng experiment: `runs/E06_*/notes.md`, `runs/E07*/notes.md`.

| Experiment | Việc làm | Dữ liệu |
|---|---|---|
| `E06_gopro_eval_mprnet` | MPRNet (CVPR 2021, CNN 3 stage), checkpoint chính thức, full-frame fp16 | 1111 ảnh |
| `E07_gopro_eval_nafnet` | NAFNet-width64 (ECCV 2022, CNN đơn giản) + TLC như config test chính thức, full-frame fp16 | 1111 ảnh |
| `E07b_model_complexity` | Số tham số và GFLOPs (256×256) của Restormer / MPRNet / NAFNet, trên GPU | |
| `E07c_gopro_eval_nafnet_noTLC_subset112` | (bổ sung) NAFNet **không** TLC, để tách đóng góp của TLC | 112 ảnh (tập con E05) |
| `E07d_gopro_eval_nafnet_fp32_subset112` | (bổ sung) NAFNet + TLC ở **fp32**, để kiểm tra fp16 không làm lệch | 112 ảnh (tập con E05) |

## 9.1. Code và checkpoint

Hai repo được clone vào `baselines/` (không sửa gì; URL, commit, SHA-256: `baselines/README.md`; thư mục này bị `.gitignore`, chỉ README được track):

| Model | Repo @ commit | Checkpoint (tải bằng `gdown` từ Google Drive của tác giả, link trong README của họ) |
|---|---|---|
| MPRNet | `swz30/MPRNet` @ `43feb2a` | `Deblurring/pretrained_models/model_deblurring.pth` (80,5 MB), id `1QwQUVbk6YVOJViCsOKYNykCsdJSVGRtb` |
| NAFNet | `megvii-research/NAFNet` @ `2b4af71` | `experiments/pretrained_models/NAFNet-GoPro-width64.pth` (271,8 MB), id `1S0PVRbyTakYY9a82kujgZLbMihfNBLfC` |

`scripts/baseline_models.py` (`build_model(name, weights, tlc)`) dựng Restormer / MPRNet / NAFNet từ code gốc của từng repo và nạp checkpoint bằng `torch.load(weights_only=True)` + `load_state_dict(strict=True)`
(cả hai checkpoint nạp `strict=True` thành công; MPRNet 20,13 M tham số, NAFNet 67,89 M). NAFNet và Restormer cùng có package tên `basicsr` nhưng code khác nhau, nên file kiến trúc của NAFNet được nạp dưới một package `basicsr` giả tạm
rồi `sys.modules` được trả lại như cũ; mọi thứ nằm trong `scripts/`, không sửa `Restormer/` hay `baselines/`. `fvcore` và `ptflops` được cài thêm (xem [01](01_setup_env.md) mục 1.6).

## 9.2. Giao thức

Giống E04: đọc PNG → `/255` → (reflect-pad lên bội số của model: 8 cho MPRNet, 16 cho NAFNet; 1280×720 chia hết cho cả hai nên không pad) → **một forward cho cả khung hình** dưới
`torch.autocast(float16)` (trọng số fp32) → cắt pad → `clamp(0,1)` → `img_as_ubyte` → PNG → `scripts/eval_psnr_ssim.py` (PSNR MATLAB trên uint8 RGB; SSIM (b) `basicsr` 3D ≈ MATLAB; SSIM (a) `skimage`).
Cùng 1111 ảnh và cùng GT với E03/E04. Trung bình theo ảnh.

- **MPRNet:** `Deblurring/test.py` gốc dùng `restored[0]` (output stage cuối, hai output kia là stage trung gian), `clamp`, không pad cho GoPro. Ta làm giống hệt, trừ fp16 và bỏ `nn.DataParallel`.
  Số công bố: 32.66 dB / 0.959 (paper; repo không ghi). fp32 full-frame bị OOM (đã cấp 5,06 GiB / 7,62 GiB rồi xin thêm 676 MiB; thử 4 ảnh, không log), nên fp16 là bắt buộc như Restormer; fp16 vừa (4,26 GiB), **không cần fallback tile**.
- **NAFNet:** config test chính thức `options/test/GoPro/NAFNet-width64.yml` dùng **`NAFNetLocal` = TLC** (Test-time Local Converter, Chu et al.), ảnh **full-frame fp32**, SSIM 3D của `basicsr` NAFNet (giống `ssim_basicsr` của ta). Vậy **số công bố
  (paper 33.69 / 0.967; `readme.md` 33.7103 / 0.9668) là NAFNetLocal, full-frame, fp32**. Ta chạy TLC bật (đúng test-time setup của tác giả) và fp16 (cùng giao thức với E04/E06); E07d chứng tỏ fp16 ≈ fp32, E07c cho biết TLC đóng góp bao nhiêu.
  TLC thay `AdaptiveAvgPool2d(1)` trong Simplified Channel Attention bằng trung bình cục bộ có cửa sổ cố định (kernel 384 px ở độ phân giải ảnh, tính theo patch train 256) vì model được train trên patch 256 nhưng test trên ảnh 1280×720.
- **Restormer (so sánh):** E04 (full-frame fp16, giao thức chuẩn) và E03 (tiled 720/64 fp32) được dùng lại; không chạy lại.

## 9.3. Scripts mới

| Script | Việc làm |
|---|---|
| `scripts/baseline_models.py` | `build_model('restormer'\|'mprnet'\|'nafnet', weights='auto', tlc=False)` → `(model, factor, weights)` |
| `scripts/model_complexity.py` | params + GFLOPs @256×256 bằng `torch.utils.flop_counter.FlopCounterMode` (GPU), chia đôi để 1 multiply-add = 1 FLOP như paper |
| `scripts/test_baseline_deblur.py` | suy luận GoPro cho `--model mprnet\|nafnet\|restormer`: `--tile 0` full-frame (mặc định) hoặc `--tile N --tile_overlap M` (cùng cách chia/trộn cửa sổ như `test_motion_deblur_tiled.py`, dành cho E10), `--precision`, `--tlc`, `--file_list`; ghi thời gian và VRAM đỉnh |
| `scripts/baseline_gopro_eval.sh` | driver: lấy mẫu `nvidia-smi`, chạy script trên, rồi `eval_psnr_ssim.py` (4 worker); tương tự `e03_gopro_eval.sh` nhưng cho baseline. Biến môi trường `MODEL, PRECISION, TLC, TILE, OVERLAP, FILE_LIST, PAPER_PSNR, PAPER_SSIM` |
| `scripts/summarize_p1.py` | đọc `results/experiments.csv` (attempt hợp lệ cuối của mỗi experiment) → `results/P1_baselines_gopro.{csv,md}`, `P1_paired_tests.csv`, `P1_nafnet_variants_subset112.csv`, `P1_paired_tests_subset112.csv` |

Thay đổi nhỏ ở script cũ: `eval_psnr_ssim.py` có thêm `--paper_psnr/--paper_ssim` (mặc định vẫn là số của Restormer, nên E03–E05 không đổi); `run.sh` chấp nhận tên experiment có chữ cái thường sau số (`E07b_...`).
Ảnh output nằm ở `baselines/results/<EXP_ID>/<attempt>/GoPro/` (không vào git).

## 9.4. Lệnh chạy

```bash
cd ~/DiHoc/CV/BTL
free -h                                   # máy 14 GB RAM, GPU 8 GB: kiểm tra trước, chạy GPU tuần tự từng job một
R="conda run --no-capture-output -n restormer"

$R scripts/run.sh -n "..." E07b_model_complexity -- python scripts/model_complexity.py                      # 3 s
$R scripts/run.sh -n "..." E06_gopro_eval_mprnet -- env MODEL=mprnet PRECISION=fp16 PAPER_PSNR=32.66 PAPER_SSIM=0.959 \
    bash scripts/baseline_gopro_eval.sh                                                                    # 2968 s (suy luận 2081 + đánh giá ~14 phút)
$R scripts/run.sh -n "..." E07_gopro_eval_nafnet -- env MODEL=nafnet TLC=1 PRECISION=fp16 PAPER_PSNR=33.69 PAPER_SSIM=0.967 \
    bash scripts/baseline_gopro_eval.sh                                                                    # 1616 s (suy luận 733 + đánh giá ~14 phút)
SUB=$PWD/runs/E05_gopro_tile_sweep/subset_files.txt
$R scripts/run.sh -n "..." E07c_gopro_eval_nafnet_noTLC_subset112 -- env MODEL=nafnet TLC=0 PRECISION=fp16 FILE_LIST=$SUB bash scripts/baseline_gopro_eval.sh   # 154 s
$R scripts/run.sh -n "..." E07d_gopro_eval_nafnet_fp32_subset112 -- env MODEL=nafnet TLC=1 PRECISION=fp32 FILE_LIST=$SUB bash scripts/baseline_gopro_eval.sh   # 189 s

$R python scripts/summarize_p1.py                                                                          # bảng + kiểm định ghép cặp
$R python scripts/paired_psnr.py runs/E04_gopro_eval_fullframe_fp16/latest/per_image.csv runs/E06_gopro_eval_mprnet/latest/per_image.csv
```

Trước khi chạy, script được thử trên 4 ảnh (không log, output ở thư mục tạm): MPRNet fp16 vừa, fp32 OOM; NAFNet fp16 và fp32 vừa (~2 GiB); PSNR các ảnh hợp lý.
**Không đếm FLOPs bằng ptflops/fvcore trên CPU với Restormer** (đã gây OOM RAM); E07b chạy trên GPU.

## 9.5. Kết quả chính (1111 ảnh, `results/P1_baselines_gopro.csv`)

| Model | Giao thức | PSNR (dB) | SSIM (b) basicsr 3D | SSIM (a) skimage | Công bố PSNR / SSIM | Params (M) | GFLOPs @256² | s/ảnh | VRAM torch (GiB) | VRAM nvidia-smi (MiB) |
|---|---|---|---|---|---|---|---|---|---|---|
| Restormer (E04) | full-frame, fp16 | **32.918** | 0.9611 | 0.9398 | 32.92 / 0.961 | 26.13 | 154.9 | 1.41 | 4.21 | 5854 |
| Restormer (E03) | tiled 720/64, fp32 | 33.228 | 0.9633 | 0.9430 | 32.92 / 0.961 | 26.13 | 154.9 | 2.99 | 4.48 | 6368 |
| MPRNet (E06) | full-frame, fp16 | **32.658** | 0.9589 | 0.9362 | 32.66 / 0.959 | 20.13 | 759.4 | 1.87 | 4.26 | 5359 |
| NAFNet-w64 + TLC (E07) | full-frame, fp16 | **33.710** | 0.9668 | 0.9473 | 33.69 / 0.967 (readme: 33.7103 / 0.9668) | 67.89 | 63.0 | 0.66 | 2.04 | 2613 |
| (ảnh mờ, identity) | | 25.640 | 0.8597 | 0.7903 | | | | | | |

- **Cả ba model được tái lập trong ±0.02 dB so với số công bố** (Restormer −0.002, MPRNet −0.002, NAFNet +0.020 so với paper và −0.0003 so với số của readme NAFNet; SSIM(b) lệch ≤ 0.0002), nên giao thức full-frame fp16 + bộ đánh giá của ta là một proxy tốt của giao thức gốc.
  Chênh lệch ở mức 0.00x dB không nên đọc là "tái lập chính xác" (xem [08](08_eval_fullframe_and_tile_sweep.md)); tuy nhiên ở NAFNet ta còn có số công bố 4 chữ số thập phân khớp tới 0.0003 dB.
- **Thứ hạng cùng giao thức (full-frame fp16): NAFNet 33.71 > Restormer 32.92 > MPRNet 32.66.** Cùng thứ hạng ở SSIM (a) và (b), gain so với ảnh mờ (+8.07 / +7.28 / +7.02 dB).
  Ngay cả Restormer tiled 720/64 (E03, 33.23, giao thức khác) vẫn thấp hơn NAFNet 0.48 dB.
- **Tốc độ/VRAM (RTX 4060 Laptop 8 GB, GPU dùng chung, ước lượng):** NAFNet nhanh nhất (0,66 s/ảnh; 2,1× nhanh hơn Restormer) và ít VRAM nhất; MPRNet chậm nhất (1,87 s) dù ít tham số nhất. FLOPs không tỷ lệ với thời gian:
  MPRNet có FLOPs gấp 4,9× Restormer nhưng chỉ chậm 1,3×. Số của E04 đo trước E06/E07 (hôm trước), nên so sánh thời gian chỉ nên đọc ở mức độ lớn.

### Kiểm định ghép cặp (PSNR từng ảnh, d = A − B, cả 1111 ảnh; `results/P1_paired_tests.csv`)

| A − B | mean d (dB) | std d | 95% CI | A tốt hơn | t-test p | Wilcoxon p |
|---|---|---|---|---|---|---|
| **Restormer (E04) − MPRNet (E06)** | **+0.260** | 0.498 | [+0.231, +0.289] | 909/1111 (81,8%) | 4e-60 | 9e-93 |
| **NAFNet (E07) − Restormer (E04)** | **+0.792** | 1.038 | [+0.731, +0.853] | 968/1111 (87,1%) | 8e-113 | 1e-140 |
| NAFNet (E07) − MPRNet (E06) | +1.052 | 1.072 | [+0.989, +1.115] | 1005/1111 (90,5%) | 7e-165 | 6e-159 |
| NAFNet (E07) − Restormer tiled 720/64 (E03) | +0.482 | 0.804 | [+0.435, +0.530] | 878/1111 (79,0%) | 3e-76 | 1e-108 |

p-value hai phía, không hiệu chỉnh cho việc so nhiều cặp (không đổi kết luận vì p rất nhỏ). Trong bảng, "A tốt hơn" cho hàng 2 = 1111 − 143 (Restormer tốt hơn ở 143 ảnh).
Theo sequence (PSNR trung bình, 11 sequence): Restormer hơn MPRNet ở 10/11 (ngoại lệ `GOPR0410_11_00`: −0.03 dB); NAFNet hơn Restormer ở 10/11 (ngoại lệ `GOPR0396_11_00`: −0.14 dB), nhiều nhất ở `GOPR0881_11_01` (+1.54),
`GOPR0410_11_00` (+1.53), `GOPR0854_11_00` (+1.44), `GOPR0862_11_00` (+1.37).

**Ảnh khó:** `GOPR0384_11_05-004081` là ảnh thấp nhất của cả E03 (23.25) và E06 (MPRNet 21.05, tệ hơn ảnh mờ 21.58) và E07 (24.30); Restormer full-frame (E04) cho 27.60. NAFNet có 1 ảnh kém hơn input (`GOPR0384_11_00-000087`, −0.16 dB);
Restormer full-frame không có ảnh nào kém hơn input, MPRNet có 1. Giả thuyết chưa kiểm chứng về nguyên nhân của các ảnh này: lệch căn chỉnh dưới pixel giữa GT và ảnh mờ (xem E03).

## 9.6. Độ phức tạp (E07b)

| Model | Params (M) | GFLOPs @ 256×256 |
|---|---|---|
| Restormer | 26.13 | 154.88 |
| MPRNet | 20.13 | 759.41 |
| NAFNet-w64 | 67.89 | 63.05 |

`FlopCounterMode`, 1 multiply-add = 1 FLOP (như paper), trên GPU, trọng số ngẫu nhiên. Đối chiếu với `fvcore` ở bước chuẩn bị (không log): 154.88 / 760.0 / 63.09, khớp. **Restormer 154.9 so với ~140 trong paper** coi là khác quy ước/công cụ đếm
(số tham số khớp paper; nguyên nhân chính xác chưa xác định), không phải khác kiến trúc; ba model dưới cùng một bộ đếm nên so được với nhau. Cảnh báo: FLOPs đếm theo conv/matmul, không phản ánh bộ nhớ, nên không dự đoán chính xác thời gian
(MPRNet: ít tham số nhất nhưng FLOPs nhiều nhất; NAFNet: nhiều tham số nhất nhưng FLOPs ít nhất và nhanh nhất).

## 9.7. NAFNet: đóng góp của TLC và độ chính xác (E07c, E07d; 112 ảnh của E05)

| 112 ảnh (E05) | PSNR | SSIM (b) |
|---|---|---|
| NAFNet + TLC, fp16 (E07 trên 112 ảnh) | **33.547** | 0.9649 |
| NAFNet + TLC, **fp32** (E07d) | 33.547 | 0.9649 |
| NAFNet **không TLC**, fp16 (E07c) | 32.999 | 0.9617 |
| Restormer tile 384/64 fp32 (E05, cấu hình tốt nhất) | 33.504 | 0.9642 |
| Restormer full-frame fp16 (E04) | 32.828 | 0.9602 |
| MPRNet full-frame fp16 (E06) | 32.512 | 0.9567 |

(`results/P1_nafnet_variants_subset112.csv`, `results/P1_paired_tests_subset112.csv`)

- **fp16 vs fp32 (NAFNet + TLC): −0.0003 dB** (CI [−0.0006, +0.0001], chênh lớn nhất trên một ảnh 0.006 dB). fp16 không làm lệch số của NAFNet (cùng kết luận với E05: tile 720 của Restormer fp16 = fp32 tới 0.0005 dB).
- **TLC: +0.549 dB** (E07 − E07c; CI [+0.402, +0.695]; 97/112 ảnh; p = 3e-11), tập trung ở một số ảnh (trung vị +0.24; lớn nhất +4.11 dB ở `GOPR0881_11_01-000240`). Không có TLC NAFNet vẫn hơn Restormer full-frame
  **+0.171 dB** (CI [+0.100, +0.241], 89/112 ảnh, p = 5e-6).
- **NAFNet + TLC − Restormer tile 384/64 = +0.043 dB** (CI [−0.013, +0.099], 58/112 ảnh, p = 0.13): không phân biệt được. Diễn giải thận trọng: phần lớn khoảng cách +0.79 dB giữa NAFNet và Restormer trong bảng chính phụ thuộc vào việc model có dùng
  *thống kê cục bộ lúc test* hay không: TLC của NAFNet (+0.55 dB) và tile nhỏ của Restormer (+0.68 dB ở tile 384, E05) có cùng độ lớn. **Đây mới là quan sát tương quan**, không phải kết luận nhân quả:
  (i) tile 384 được chọn là tốt nhất trên chính tập con này nên hơi lạc quan cho Restormer; (ii) tile của Restormer còn trộn các cửa sổ chồng lấn (một dạng ensemble), TLC thì chỉ đổi pooling; (iii) chỉ 112 ảnh.
  E10 (tile cho baseline) sẽ kiểm tra thêm.
- TLC làm NAFNet chậm hơn khoảng 22% (0,54 → 0,66 s/ảnh, ước lượng từ hai lần chạy khác nhau) và không đổi VRAM.

## 9.8. Nhận xét tổng hợp và lưu ý khi báo cáo

- **Số để đưa vào bảng chính của báo cáo (cùng giao thức full-frame fp16, 1111 ảnh): NAFNet-w64 33.710 / 0.9668 (có TLC); Restormer 32.918 / 0.9611; MPRNet 32.658 / 0.9589.** Ghi rõ: fp16 autocast, và NAFNet dùng TLC như config chính thức của tác giả
  (không TLC: kém 0.55 dB trên tập con 112 ảnh). Cả ba khớp số công bố tới ≤ 0.02 dB.
- **Điều bất ngờ nhất:** trên GoPro, NAFNet (CNN không attention, không kích hoạt phi tuyến) **hơn Restormer 0.79 dB** với **ít FLOPs hơn 2,5×**, **nhanh hơn 2,1×** và ít VRAM hơn (nhưng nhiều tham số hơn 2,6×). Điều này phù hợp với số của chính paper NAFNet
  (33.69 > 32.92) chứ không phải do ta chạy sai: ta tái lập cả hai số. Restormer vẫn hơn MPRNet 0.26 dB đúng như paper của nó, với FLOPs ít hơn 4,9×. Nói cách khác "Transformer vs CNN" không quyết định kết quả trên GoPro; ngay cả tile 384 của Restormer chỉ ngang NAFNet-TLC.
- **Giới hạn:** (1) mới một checkpoint cho mỗi model, một lần chạy (suy luận là xác định, nên không có phương sai theo seed; khác biệt giữa các model đã kiểm định ghép cặp trên 1111 ảnh); (2) không có MATLAB nên SSIM (b) chỉ là xấp xỉ của số trong paper
  (khớp trong ≤ 0.0002 ở cả ba model, nên xấp xỉ tốt); (3) fp16 chứ không phải fp32 (đã kiểm tra tác động ≈ 0 với NAFNet và Restormer-tile720; với MPRNet và Restormer full-frame fp32 không chạy được trên 8 GB);
  (4) thời gian đo trên GPU laptop dùng chung, coi là ước lượng; (5) kết luận về TLC / tile dựa trên 112 ảnh và là tương quan.
- **Đã làm ở P2 (xem [10](10_tile_ablation.md)):** tile cho MPRNet/NAFNet (E10): cả hai cũng được lợi cùng cỡ Restormer (tile 384/64: +0.52 / +0.54 dB vs +0.68), nên hiện tượng không riêng Restormer; và E09 (1111 ảnh): NAFNet + TLC hơn Restormer tile 384 **+0.069 dB** (CI [+0.042, +0.097]), tức khoảng cách "không phân biệt được" trên 112 ảnh ở mục 9.7 nhỏ nhưng có thật.
