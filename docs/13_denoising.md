# 13. Gaussian color denoising (P5): Restormer vs DRUNet (E16, E17)

Đề tài là *Image Denoising and Deblurring using Transformer-based Image Restoration* (`instruction.txt`); P0-P4 (doc 07-12) mới làm **deblurring**. P5 làm nửa còn lại: **khử nhiễu Gaussian ảnh màu**, chỉ **đánh giá** (không train),
dùng đúng checkpoint của tác giả Restormer, so với **một baseline CNN (DRUNet)** trên cùng ảnh, cùng nhiễu, cùng seed, cùng metric.
Quy ước log/attempt: [00](00_logging.md). Ghi chú từng experiment: `runs/E16*/notes.md`, `runs/E17*/notes.md`, `runs/E18*/notes.md`.

| Experiment | Việc làm | Dữ liệu |
|---|---|---|
| `E16_gaussian_color_restormer_blind` | Restormer **blind** (một model cho mọi mức nhiễu), σ = 15/25/50 | CBSD68, Kodak24, McMaster, Urban100 (210 ảnh × 3 σ) |
| `E16b_gaussian_color_restormer_nonblind` | Restormer **non-blind** (một checkpoint cho mỗi σ) | như trên |
| `E16c_gaussian_color_restormer_blind_fp16` | (kiểm tra) như E16 nhưng **toàn bộ** fp16 | như trên |
| `E16d_official_script_check` | (kiểm tra) chạy **nguyên văn** `test_gaussian_color_denoising.py` + `evaluate_gaussian_color_denoising.py` của repo, so từng pixel với wrapper | CBSD68, Kodak24, McMaster |
| `E17_gaussian_color_drunet` | **Baseline**: DRUNet-color (Zhang et al., TPAMI 2021, CNN U-Net-ResNet, nhận thêm *noise level map*), giao thức suy luận chính thức của DPIR | như E16 |
| `E17b_gaussian_color_drunet_fullimage` | (kiểm tra) DRUNet chạy cả ảnh một lần thay vì 4 góc phần tư của DPIR | như E16 |
| `E18_kodak500crop_restormer_blind`, `E18b_kodak500crop_drunet` | (kiểm tra dữ liệu) Kodak24 dạng **crop 500×500** của repo FFDNet, để giải thích vì sao phải dùng Kodak24 gốc 768×512 | 24 ảnh crop |

## 13.1. Dữ liệu test: nguồn, tải, kiểm tra

Link Google Drive trong `Restormer/Denoising/download_data.py` (`--data test --noise gaussian`, file `gaussian_test.zip`, id `1mwMLt-niNqcQpfN_ZduG9j4k6P_ZkOl0`) **không tải được bằng `gdown`** (đã thử một lần,
`Cannot retrieve the public link of the file`, log `logs/p5_download_gaussian_test.log`), nên từng bộ được lấy từ **nguồn gốc / mirror công khai**, đặt đúng cấu trúc mà script test của Restormer đọc
(`Restormer/Denoising/Datasets/test/<tên bộ>/`). Lệnh dưới đây chạy được nguyên văn (không cần trình duyệt, không cài thêm gói):

```bash
cd ~/DiHoc/CV/BTL/Restormer/Denoising/Datasets
mkdir -p Downloads test/CBSD68 test/Kodak test/McMaster test/Urban100

# (a) CBSD68 (68 ảnh) và McMaster (18 ảnh): bộ test của tác giả DnCNN/FFDNet/DRUNet (Kai Zhang), repo cszn/FFDNet, chỉ lấy thư mục testsets
mkdir -p Downloads/ffdnet_repo && cd Downloads/ffdnet_repo
git clone --depth 1 --filter=blob:none --sparse https://github.com/cszn/FFDNet src
git -C src sparse-checkout set testsets          # HEAD lúc tải: e787f46df2f374ff3591186706229cb9a0591fea (2021-10-10)
cd ../..
cp Downloads/ffdnet_repo/src/testsets/CBSD68/*   test/CBSD68/
cp Downloads/ffdnet_repo/src/testsets/McMaster/* test/McMaster/      # 1.tif ... 18.tif, 500x500

# (b) Kodak24 GỐC 768x512 (24 ảnh PNG): mirror Hugging Face msdkhairi/kodak (rev ae8e0235...)
mkdir -p Downloads/kodak_msdkhairi && cd Downloads/kodak_msdkhairi
curl -L --retry 5 -o kodak.zip https://huggingface.co/datasets/msdkhairi/kodak/resolve/main/kodak.zip && unzip -q kodak.zip && cd ../..
cp Downloads/kodak_msdkhairi/kodak/*.png test/Kodak/

# (c) Urban100 (100 ảnh PNG, kích thước gốc, cạnh dài thường 1024): mirror Hugging Face eugenesiow/Urban100 (rev fb0d8a4c...), file HR = ảnh gốc
mkdir -p Downloads/urban100_eugenesiow && cd Downloads/urban100_eugenesiow
curl -L --retry 5 -o Urban100_HR.tar.gz https://huggingface.co/datasets/eugenesiow/Urban100/resolve/main/data/Urban100_HR.tar.gz && tar -xzf Urban100_HR.tar.gz && cd ../..
cp Downloads/urban100_eugenesiow/Urban100_HR/*.png test/Urban100/
for d in CBSD68 Kodak McMaster Urban100; do echo $d $(ls test/$d | wc -l); done     # 68 24 18 100
```

| Bộ | Số ảnh | Kích thước | Nguồn | Ghi chú |
|---|---|---|---|---|
| CBSD68 | 68 | 481×321 / 321×481 (8-bit PNG) | `cszn/FFDNet` `testsets/CBSD68` | khớp số công bố (DRUNet 34.304 / 31.692 / 28.508 so với 34.30 / 31.69 / 28.51) |
| Kodak24 | 24 | 768×512 / 512×768 | HF `msdkhairi/kodak` | **bản gốc**; khớp số công bố (xem dưới) |
| McMaster | 18 | 500×500 (TIFF) | `cszn/FFDNet` `testsets/McMaster` | khớp số công bố (DRUNet 35.405 / 33.146 / 30.082 so với 35.40 / 33.14 / 30.08) |
| Urban100 | 100 | cạnh dài 1024 ở 95/100 ảnh (0,58-1,23 Mpixel; lớn nhất 1280×960) | HF `eugenesiow/Urban100` (`Urban100_HR.tar.gz`) | ảnh gốc, không phải bản thu nhỏ |

SHA-256 của toàn bộ 210+ file ảnh: `runs/E16_gaussian_color_restormer_blind/testsets_sha256.txt`.

**Hai bẫy dữ liệu đã gặp (đều đã được kiểm chứng bằng số công bố):**

1. **Kodak24 trong repo FFDNet là bản crop giữa 500×500, không phải bản gốc 768×512.** Chạy DRUNet (giao thức chính thức) trên bản crop cho 35.19 / 32.78 / 29.72 dB, thấp hơn số công bố (35.31 / 32.89 / 29.86) khoảng 0,12-0,14 dB,
   trong khi CBSD68 và McMaster cùng nguồn khớp tới 0,004 dB. Trên **bản gốc 768×512** DRUNet cho 35.312 / 32.895 / 29.869 và Restormer blind cho 35.440 / 33.023 / 30.002 (công bố 35.44 / 33.02 / 30.00), tức khớp. Vì vậy bảng chính dùng
   Kodak24 gốc; bản crop được giữ ở `Datasets/test/Kodak500_ffdnet_crop/` và chạy lại như E18 / E18b để có số liệu có log.
2. **Mirror `delta-prox/Urban100` (file `img_XXX_SRF_2_HR.png`) là ảnh đã thu nhỏ một nửa (512×340 ...)**, không phải Urban100 gốc (1024×680 ...). Đã tải thử, thấy kích thước sai, bỏ và dùng `eugenesiow/Urban100`.
   Nếu dùng nhầm bản thu nhỏ thì PSNR của Urban100 sẽ không so được với paper.

## 13.2. Checkpoint

| Model | Checkpoint | Nguồn |
|---|---|---|
| Restormer blind | `Restormer/Denoising/pretrained_models/gaussian_color_denoising_blind.pth` | đã có từ [06](06_checkpoints.md) (mirror HF `deepinv/Restormer`, SHA-256 `4e2314da...`) |
| Restormer non-blind | `gaussian_color_denoising_sigma{15,25,50}.pth` cùng thư mục | như trên (`5841e0d2...`, `8ecc333d...`, `5dad2b7f...`) |
| DRUNet-color | `baselines/DPIR/model_zoo/drunet_color.pth` (130 579 305 B, SHA-256 `479abe3c...`) | release `v1.0` của `cszn/KAIR` trên GitHub: `curl -L -o drunet_color.pth https://github.com/cszn/KAIR/releases/download/v1.0/drunet_color.pth` |

Code DRUNet: **`cszn/DPIR` @ `15bca3fcc1f3cc51a1f99ccf027691e278c19354`** (repo chính thức của DRUNet; có `main_dpir_denoising.py`, tức giao thức test gốc), clone vào `baselines/DPIR/` và ghi trong `baselines/README.md`. Ban đầu định dùng KAIR, nhưng
bản KAIR hiện tại không có `main_test_drunet.py` và chỉ có testsets Set12/Set5; DPIR mới là nơi giữ code test, và checkpoint vẫn lấy từ release của KAIR (đúng URL mà `DPIR/main_download_pretrained_models.py` dùng). Không sửa gì trong `Restormer/` và `baselines/DPIR/`.
Không `pip install` gì thêm: `scikit-image`, `opencv`, `natsort`, `matplotlib`, `scipy` đã có trong env `restormer`.

DRUNet (32,64 M tham số) được train với σ ∈ [0, 50] (README của DPIR xác nhận dải này; cùng dải với Restormer blind) và, theo paper DRUNet (không kiểm lại trong repo), trên cùng họ dữ liệu với Restormer (BSD400 + DIV2K + Flickr2K + WED); nhận thêm một kênh *noise level map* (σ/255 không đổi); Restormer blind không cần σ.

## 13.3. Giao thức (chung cho E16 và E17)

Đọc từ `Restormer/Denoising/test_gaussian_color_denoising.py` và `evaluate_gaussian_color_denoising.py`; giao thức nhiễu của DPIR (`main_dpir_denoising.py`) giống hệt (chênh ≤ 1 ulp float32 ở bước chia 255).

1. Đọc ảnh uint8 RGB (`cv2.imread` + BGR→RGB) → `float32 / 255`.
2. **`np.random.seed(0)` rồi `img += np.random.normal(0, σ/255, img.shape)` cho từng ảnh** (seed được đặt lại cho mỗi ảnh, nên nhiễu chỉ phụ thuộc kích thước ảnh và σ, không phụ thuộc thứ tự file). **Không clip, không lượng tử hoá** nhiễu: model nhận ảnh nhiễu thực.
3. Model: Restormer reflect-pad lên bội số của 8 rồi chạy **cả ảnh một lần**, fp32; DRUNet nhận thêm kênh σ/255 và chạy theo `utils_model.test_onesplit(refield=64)` của DPIR (cắt ảnh thành 4 góc phần tư chồng lấn, mỗi góc là bội của 64 px, mỗi góc qua mạng một lần).
4. `clamp(0,1)` → `img_as_ubyte` → PNG.
5. **PSNR** trên uint8 RGB, MSE trên mọi pixel và kênh (`utils.calculate_psnr` của Restormer = `psnr_matlab` của `eval_psnr_ssim.py`), trung bình **theo ảnh**. **SSIM**: `skimage` 2D từng kênh (cửa sổ Gauss 11×11, σ=1,5) rồi trung bình
   ("SSIM (a)" của các bảng deblurring); đối chiếu với `calculate_ssim` của chính DPIR (cột `ssim_dpir`): **trùng đến 3e-14 ở mọi ảnh** (cùng công thức). Paper Restormer **chỉ công bố PSNR** cho denoising Gaussian (Bảng 5), nên **không có SSIM công bố** để so.
6. Số đã công bố: **Bảng 5 của paper Restormer** (arXiv 2111.09881, đọc trực tiếp từ PDF). Paper chia hai super-row: *"learning a single model to handle various noise levels"* (DRUNet và **Restormer blind** nằm ở đây) và *"a separate model for each noise level"* (**Restormer non-blind**).

Thay đổi so với script gốc, và lý do (xem 13.4): (i) wrapper chạy **từng ảnh** và đo thời gian; (ii) với **Urban100**, fp32 cả ảnh **không vừa GPU 8 GB** ở 51/100 ảnh (ảnh ≳ 0,7 Mpixel, ví dụ 768×1024; ranh giới 0,70-0,72 Mpixel, hơi phụ thuộc phân mảnh bộ nhớ),
nên những ảnh đó được **chạy lại ở fp16 autocast** (`--oom_fallback fp16`, ghi vào cột `precision` của `per_image.csv` và `n_fp16_fallback`); E16c chạy **toàn bộ** ở fp16 để chứng minh fp16 không làm lệch (xem 13.6).
CBSD68, Kodak24 và McMaster chạy fp32 hoàn toàn đúng như script gốc.

## 13.4. Code mới (chỉ trong `scripts/`, không sửa `Restormer/`, `baselines/DPIR/`, và không đổi script cũ nào)

| Script | Việc làm |
|---|---|
| `scripts/denoise_models.py` | `build_denoiser('restormer_blind' \| 'restormer_sigma' \| 'drunet', sigma, drunet_mode)`: dựng model từ code gốc của từng repo, nạp checkpoint `weights_only=True` + `strict=True`; `RestormerPadded` (reflect-pad bội 8 như script gốc), `DRUNetColor` (ghép kênh σ + `onesplit` chính thức hoặc cả ảnh). Package `models`/`utils` của DPIR được nạp rồi gỡ khỏi `sys.modules` (tên quá chung, trùng `Restormer/Denoising/utils.py`) |
| `scripts/test_gaussian_denoise.py` | suy luận + PSNR/SSIM + thời gian, **một ảnh một lần**, cho cả hai model, cùng một giao thức; ghi PNG, `per_image.csv`, `metrics.json` phẳng; params + GFLOPs @256 qua `complexity()` của `model_complexity.py` (import, không sửa) |
| `scripts/p5_denoise_eval.sh` | driver cho `run.sh` (biến môi trường `MODEL, SIGMAS, DATASETS, PRECISION, OOM_FALLBACK, DRUNET_MODE, DATA_ROOT`); ảnh output ở `Restormer/Denoising/results/<EXP_ID>/<attempt>/` hoặc `baselines/results/<EXP_ID>/<attempt>/` |
| `scripts/p5_official_check.sh`, `scripts/p5_compare_official.py` | E16d: chạy nguyên văn script test/evaluate của Restormer rồi so từng pixel với wrapper |
| `scripts/p5_queue.sh` | hàng đợi tuần tự E16b → E17 → E16d → E16c → E17b → E18 → E18b (một job GPU một lúc) |
| `scripts/summarize_p5.py` | `results/P5_denoising.{csv,md}`, `P5_paired_tests.csv`, `P5_drunet_padding_check.csv` |
| `scripts/p5_qualitative.py` | `results/figures/P5_qualitative_sigma50.png` |

## 13.5. Lệnh chạy

```bash
cd ~/DiHoc/CV/BTL
free -h                                   # máy 14 GB RAM, GPU 8 GB: chạy GPU tuần tự từng job một, không chạy trên CPU
R="conda run --no-capture-output -n restormer"

$R scripts/run.sh -n "..." -s 0 E16_gaussian_color_restormer_blind -- env MODEL=restormer_blind OOM_FALLBACK=fp16 bash scripts/p5_denoise_eval.sh       # 1155 s
$R bash scripts/p5_queue.sh               # E16b, E17, E16d, E16c, E17b, E18, E18b lần lượt (tổng ~1 giờ), log: logs/p5_queue.log
$R python scripts/summarize_p5.py         # bảng + kiểm định ghép cặp
$R python scripts/p5_qualitative.py       # hình định tính sigma = 50
```

## 13.6. Kết quả (`results/P5_denoising.{csv,md}`, `results/P5_paired_tests.csv`)

Mọi số bên dưới là **một lần chạy xác định** (nhiễu cố định bằng seed 0) trên toàn bộ ảnh của từng bộ; PSNR (dB) trung bình theo ảnh; SSIM = skimage 2D từng kênh (paper không công bố SSIM nên cột "công bố" chỉ có PSNR).
"Công bố" = Bảng 5 của paper Restormer (đã đối chiếu trực tiếp với PDF; cả hàng DRUNet lẫn hàng Restormer đều lấy từ bảng này).

### Bảng chính

| Bộ (số ảnh) | σ | Ảnh nhiễu (PSNR) | DRUNet (E17) PSNR / SSIM | công bố | **Restormer blind (E16)** PSNR / SSIM | công bố | Restormer non-blind (E16b) PSNR / SSIM | công bố | blind − DRUNet (ta) | (công bố) |
|---|---|---|---|---|---|---|---|---|---|---|
| CBSD68 (68) | 15 | 24.62 | 34.304 / 0.9344 | 34.30 | **34.386** / 0.9354 | 34.39 | 34.403 / 0.9355 | 34.40 | +0.082 | +0.09 |
| CBSD68 (68) | 25 | 20.18 | 31.692 / 0.8926 | 31.69 | **31.775** / 0.8941 | 31.78 | 31.787 / 0.8943 | 31.79 | +0.083 | +0.09 |
| CBSD68 (68) | 50 | 14.16 | 28.508 / 0.8103 | 28.51 | **28.595** / 0.8131 | 28.59 | 28.599 / 0.8130 | 28.60 | +0.087 | +0.08 |
| Kodak24 (24) | 15 | 24.61 | 35.312 / 0.9292 | 35.31 | **35.440** / 0.9304 | 35.44 | 35.474 / 0.9308 | 35.47 | +0.127 | +0.13 |
| Kodak24 (24) | 25 | 20.17 | 32.895 / 0.8917 | 32.89 | **33.023** / 0.8936 | 33.02 | 33.044 / 0.8940 | 33.04 | +0.128 | +0.13 |
| Kodak24 (24) | 50 | 14.15 | 29.869 / 0.8208 | 29.86 | **30.002** / 0.8235 | 30.00 | 30.010 / 0.8237 | 30.01 | +0.132 | +0.14 |
| McMaster (18) | 15 | 24.61 | 35.406 / 0.9324 | 35.40 | **35.551** / 0.9339 | 35.55 | 35.606 / 0.9347 | 35.61 | +0.145 | +0.15 |
| McMaster (18) | 25 | 20.18 | 33.146 / 0.9030 | 33.14 | **33.311** / 0.9057 | 33.31 | 33.345 / 0.9062 | 33.34 | +0.165 | +0.17 |
| McMaster (18) | 50 | 14.15 | 30.082 / 0.8457 | 30.08 | **30.287** / 0.8516 | 30.29 | 30.296 / 0.8517 | 30.30 | +0.204 | +0.21 |
| Urban100 (100) | 15 | 24.61 | 34.827 / 0.9505 | 34.81 | **35.056** / 0.9519 | 35.06 | 35.135 / 0.9525 | 35.13 | +0.229 | +0.25 |
| Urban100 (100) | 25 | 20.18 | 32.610 / 0.9283 | 32.60 | **32.906** / 0.9308 | 32.91 | 32.956 / 0.9313 | 32.96 | +0.296 | +0.31 |
| Urban100 (100) | 50 | 14.15 | 29.612 / 0.8835 | 29.61 | **30.016** / 0.8894 | 30.02 | 30.023 / 0.8898 | 30.02 | +0.404 | +0.41 |

- **Tái lập:** Restormer blind và non-blind khớp số công bố trong **±0,005 dB ở cả 12 ô** (tức trong sai số làm tròn 2 chữ số của paper; trung bình |lệch| 0,003 dB); DRUNet khớp trong **≤ 0,017 dB** (trung bình 0,006 dB; lớn nhất ở Urban100 σ=15, +0,017).
  Cả ba đều tái lập được, nên baseline không bị làm yếu và số của Restormer không bị "may mắn".
- **Restormer blind hơn DRUNet ở cả 12 ô**, theo cùng chiều và cùng độ lớn như paper (cột cuối): +0,08 dB (CBSD68) → +0,13 (Kodak24) → +0,15…+0,20 (McMaster) → +0,23…+0,40 (Urban100). Chênh lệch này tăng theo σ ở McMaster và Urban100, gần như phẳng ở CBSD68 và Kodak24.
- Chênh SSIM cùng chiều: +0,001…+0,006, lớn nhất ở McMaster σ=50 (+0,006) và Urban100 σ=50 (+0,006).

### Kiểm định ghép cặp (PSNR từng ảnh; d = Restormer blind − DRUNet, cùng ảnh và cùng nhiễu)

| Bộ | σ | Restormer blind − DRUNet (dB), trung bình theo ảnh | 95% CI | Restormer hơn ở | p (t-test ghép cặp) |
|---|---|---|---|---|---|
| CBSD68 | 15 | +0.082 | [+0.071, +0.093] | 67/68 ảnh | 8e-23 |
| CBSD68 | 25 | +0.083 | [+0.070, +0.096] | 67/68 ảnh | 7e-20 |
| CBSD68 | 50 | +0.087 | [+0.069, +0.104] | 67/68 ảnh | 1e-14 |
| Kodak | 15 | +0.127 | [+0.106, +0.149] | 24/24 ảnh | 1e-11 |
| Kodak | 25 | +0.128 | [+0.105, +0.151] | 24/24 ảnh | 4e-11 |
| Kodak | 50 | +0.132 | [+0.106, +0.158] | 24/24 ảnh | 4e-10 |
| McMaster | 15 | +0.145 | [+0.103, +0.188] | 18/18 ảnh | 1e-06 |
| McMaster | 25 | +0.165 | [+0.120, +0.210] | 18/18 ảnh | 5e-07 |
| McMaster | 50 | +0.204 | [+0.159, +0.249] | 18/18 ảnh | 3e-08 |
| Urban100 | 15 | +0.229 | [+0.202, +0.255] | 99/100 ảnh | 1e-31 |
| Urban100 | 25 | +0.296 | [+0.259, +0.333] | 100/100 ảnh | 7e-29 |
| Urban100 | 50 | +0.404 | [+0.354, +0.455] | 100/100 ảnh | 7e-29 |

(p hai phía, không hiệu chỉnh đa so sánh; với p nhỏ như thế không đổi kết luận. Mẫu là các ảnh trong bộ; **không có phương sai theo seed nhiễu**, xem 13.8.) Restormer thua DRUNet ở đúng 1 ảnh CBSD68 (`306005`, −0,003 / −0,024 / −0,010 dB) và 1 ảnh Urban100 σ=15 (`img_091`, −0,018 dB); ảnh được lợi nhiều nhất là Urban100 `img_040` (+0,80 / +1,18 / +1,33 dB ở σ = 15 / 25 / 50).

### Độ phức tạp và tốc độ (RTX 4060 Laptop 8 GB, dùng chung; một ảnh một lần)

| Model | Params (M) | GFLOPs @256² | forward s/ảnh: CBSD68 (481×321) | McMaster (500×500) | Kodak24 (768×512) | Urban100 (≤1024²) | VRAM đỉnh torch (GiB): CBSD68 / Kodak24 / McMaster / Urban100 |
|---|---|---|---|---|---|---|---|
| DRUNet (E17, fp32) | 32.64 | 138.8 | **0.076** | **0.108** | **0.250** | **0.441** | 0.21 / 0.35 / 0.22 / 0.67 |
| Restormer blind (E16, fp32) | **26.11** | 154.9 | 0.388 | 0.622 | 0.976 | (1.433, trộn fp16, không so được) | 1.46 / 3.43 / 2.25 / 6.47 |
| Restormer blind (E16c, **fp16** mọi ảnh) | 26.11 | 154.9 | 0.181 | 0.300 | 0.464 | 0.966 | 0.81 / 1.84 / 1.23 / 5.53 |

(Params/GFLOPs từ `complexity()` của `scripts/model_complexity.py`: `FlopCounterMode`, 1 multiply-add = 1 FLOP như paper, đầu vào 1×3×256×256; với DRUNet là một lần forward của U-Net 4 kênh vào, không tính 4 góc phần tư của suy luận chính thức. Số Restormer 154,9 GFLOPs cùng bộ đếm với doc 09; paper nêu số thấp hơn, ~140,
nguyên nhân chưa xác định, xem 9.6. Thời gian = chỉ forward, `cuda.synchronize()`, mỗi model có một lần chạy khởi động không tính; trung bình 3 σ, sai khác giữa các σ < 1%.)
Restormer **ít tham số hơn 20%** nhưng **nhiều FLOPs hơn 12%**, **chậm hơn 3,9-5,8× ở fp32** (ở fp16, nhanh gấp ~2,1× fp32, vẫn chậm hơn DRUNet-fp32 khoảng 1,9-2,8×) và dùng nhiều VRAM hơn **7-10× ở fp32** (4-8× ở fp16).

### Hình định tính, σ = 50 (`results/figures/P5_qualitative_sigma50.png`)

![Hình: denoising sigma 50](../results/figures/P5_qualitative_sigma50.png)

Hai ảnh được chọn **theo luật cố định, không chọn tay**: ảnh có chênh PSNR (Restormer − DRUNet) ở σ=50 bằng **trung vị** của bộ (Urban100 `img_075`: +0,36 dB, khoảng +0,03…+1,33; Kodak24 `kodim11`: +0,11 dB, khoảng +0,06…+0,27).
Khung vàng/crop 96×96 là cửa sổ mà hai output **khác nhau nhiều nhất** (nên cho thấy chỗ hai model bất đồng, không phải chỗ Restormer thắng); PSNR của cả ảnh và của crop ghi trong tiêu đề.
Cột: ảnh nhiễu, DRUNet, Restormer blind, ảnh gốc. Urban100 `img_075`: DRUNet 33,00 dB, Restormer 33,36 dB (crop 29,71 so với 30,15). Cả hai khôi phục được các sọc song song đều đặn của mái che; **không model nào tái tạo được vết/đường tối nhỏ** có trong ảnh gốc (chi tiết nhỏ đã mất dưới nhiễu σ=50),
và nhìn bằng mắt khác biệt giữa hai model nhỏ so với khác biệt với ảnh gốc. Kodak24 `kodim11`: 29,22 so với 29,33 dB (crop 25,49 so với 25,59), hai kết quả gần như không phân biệt được bằng mắt. Đây là **ví dụ minh hoạ**, không phải bằng chứng thống kê (bằng chứng là bảng ghép cặp ở trên).

### Các kiểm tra phụ (E16c, E16d, E17b, E18)

| Kiểm tra | Kết quả |
|---|---|
| **fp16 vs fp32** (E16c vs E16, Restormer blind) | PSNR trung bình trùng tới 3 chữ số ở 12/12 ô; chênh theo ảnh: trung bình −0,0001…−0,0002 dB, lớn nhất 0,0025 dB. → fallback fp16 của Urban100 (51/100 ảnh) vô hại. fp16 nhanh gấp ~2,1×, VRAM ~0,55× |
| **Script gốc của Restormer** (E16d) | chạy nguyên văn `test_gaussian_color_denoising.py` + `evaluate_gaussian_color_denoising.py` (CBSD68/Kodak24/McMaster; blind 3 σ + non-blind σ=25): **440/440 ảnh giống hệt từng pixel** với wrapper, PSNR của script `evaluate` trùng tới 5e-5 dB |
| **DRUNet cả ảnh một lần** (E17b) | = `onesplit` tới ≤ 0,003 dB khi H, W chia hết cho 8 (99 ảnh); **kém −0,08 / −0,13 / −0,25 dB (σ=15/25/50, trung bình) khi ảnh phải pad `replicate`** (111 ảnh; CBSD68 −0,33 dB ở σ=50; một ảnh tới −2,04 dB). Lý do chọn giao thức chính thức của DPIR cho E17 |
| **Kodak24 dạng crop 500×500** (E18, E18b) | cả hai model thấp hơn ~0,12-0,15 dB so với số công bố, chênh Restormer − DRUNet giữ nguyên (+0,13…+0,14): chỉ mức tuyệt đối sai |
| **SSIM skimage vs `calculate_ssim` của DPIR** | trùng đến 3e-14 ở mọi ảnh (cùng công thức) |

## 13.7. Phân tích

1. **Cả hai model được tái lập, và giao thức của ta là giao thức chính thức.** 36 con số (3 model × 12 ô) nằm trong 0,017 dB của số công bố; script gốc của Restormer cho PNG giống hệt từng pixel. Hai lỗi dữ liệu có thể xảy ra và đã bị bắt bằng chính số công bố
   (Kodak24 crop 500×500, Urban100 thu nhỏ một nửa; xem 13.1): **với benchmark denoising, phải kiểm tra bộ ảnh bằng cách chạy một model có số công bố đã biết** trước khi tin kết quả.
2. **Restormer tốt hơn DRUNet một cách nhất quán nhưng khiêm tốn: +0,08 đến +0,40 dB** (12/12 ô; Restormer thắng ở 626/630 lượt ảnh-σ = 99,4%; mọi p ≤ 1,3e-6). Độ lớn phụ thuộc loại ảnh: nhỏ nhất ở CBSD68 (ảnh 481×321, kết cấu tự nhiên, +0,08 dB không đổi theo σ),
   lớn nhất ở **Urban100** (ảnh độ phân giải cao, kiến trúc, đường thẳng và hoạ tiết lặp lại; +0,23 → +0,40 dB, tăng theo σ). **Giả thuyết (chưa kiểm chứng ở đây):** self-attention toàn cục theo kênh của MDTA tận dụng được cấu trúc lặp xa nhau và tích luỹ thêm ngữ cảnh khi nhiễu mạnh,
   trong khi DRUNet chỉ là chuỗi conv 3×3 (gợi ý, không phải bằng chứng: E17b cho thấy cắt ảnh thành góc phần tư với lề 64 px không đổi kết quả, tức thông tin DRUNet dùng đến từ vùng lân cận gần). Ta không có ablation denoising để tách nguyên nhân; Bảng 7 của paper (ablation trên Urban100, số của tác giả, không phải của ta: UNet-ResBlock → MDTA+GDFN, 34,42 / 32,18 / 29,11 → 34,82 / 32,61 / 29,62) cho cùng chiều.
3. **Nhưng cái giá là tính toán, không phải tham số.** Restormer có ít tham số hơn DRUNet (26,1 M so với 32,6 M) và FLOPs gần bằng (154,9 so với 138,8 G; +12%), nhưng trên GPU này **chậm hơn 3,9-5,8× ở fp32** (0,39 s so với 0,08 s cho ảnh 481×321; 0,98 s so với 0,25 s cho Kodak24)
   và **dùng nhiều VRAM hơn 7-10×** (1,5-3,4 GiB so với 0,2-0,35 GiB ở ba bộ nhỏ); Urban100 (0,58-1,23 Mpixel) **không vừa 8 GB ở fp32** với Restormer (51/100 ảnh phải chạy fp16) trong khi DRUNet chỉ cần 0,67 GiB. Ở fp16 (không làm lệch kết quả, E16c) Restormer vẫn chậm hơn DRUNet-fp32 khoảng 1,9× (Kodak24 0,46 s so với 0,25 s) đến 2,8× (McMaster 0,30 so với 0,11 s).
   FLOPs không dự đoán thời gian (cùng kết luận với doc 09 cho MPRNet/NAFNet): MDTA có nhiều phép chuyển vị, norm và kích hoạt trên feature map độ phân giải đầy đủ (bộ nhớ-bound), còn DRUNet là chuỗi conv 3×3 rất hợp với cuDNN.
   Tóm lại **+0,08…+0,40 dB đổi lại ~4-6× thời gian và ~7-10× VRAM ở fp32**; với ảnh nhỏ, 0,08 dB (CBSD68) khó có ý nghĩa thực tế.
4. **Blind hay non-blind không quan trọng với Restormer.** Model non-blind (biết σ qua việc chọn checkpoint) chỉ hơn model blind **+0,004 … +0,079 dB** (lớn nhất ở σ=15: Urban100 +0,079, McMaster +0,055; ở σ=50 CI 95% của McMaster và Urban100 chứa 0): một checkpoint blind đủ dùng, và nó **không cần báo σ**, khác DRUNet
   (nhận noise level map; ta cho DRUNet σ **đúng bằng σ thật**, tức là có lợi cho DRUNet so với Restormer blind; paper Restormer cũng nêu điểm này). So sánh công bằng nhất về thông tin: Restormer blind (không biết σ) vẫn hơn DRUNet (biết σ).
5. **Đối chiếu với deblurring (P1).** Ở GoPro, baseline CNN **NAFNet hơn Restormer 0,79 dB** (doc 09); ở Gaussian denoising, Restormer hơn baseline CNN DRUNet. Hai baseline này **không so được trực tiếp**: DRUNet (2020) cũ hơn Restormer (2022), NAFNet (2022) mới hơn;
   và repo NAFNet chính thức chỉ công bố checkpoint denoising cho SIDD (nhiễu thật), không có Gaussian màu, còn ta không train. Cho nên P5 **không** cho phép kết luận "Transformer tốt hơn CNN" hay ngược lại; nó chỉ cho biết **Restormer > DRUNet trên denoising Gaussian màu, nhỏ nhưng nhất quán và đã được kiểm chứng**,
   và rằng lợi thế của kiến trúc phụ thuộc nhiệm vụ và đối thủ (mạnh/yếu).
6. **Chi tiết giao thức ảnh hưởng nhiều hơn khác biệt giữa model ở vài chỗ** (bài học để báo cáo): DRUNet chạy "cả ảnh + replicate pad" kém chính nó 0,1-0,33 dB ở CBSD68, **gấp ~1,3-3,8 lần khoảng cách Restormer − DRUNet (0,08-0,09 dB)**; Kodak24 crop sai 0,12-0,15 dB cho cả hai model.
   Mọi so sánh model trong báo cáo vì thế chỉ có nghĩa khi cùng bộ ảnh gốc và cùng giao thức; ta đã kiểm chứng cả hai điều đó bằng số công bố.

## 13.8. Giới hạn và lưu ý khi báo cáo

- **Một checkpoint mỗi model, một thực thể nhiễu** (`np.random.seed(0)` cho từng ảnh, theo đúng giao thức). Suy luận xác định nên không có phương sai theo seed của model; ta **không đo** phương sai theo mẫu nhiễu (đổi seed) và các p-value chỉ phản ánh phương sai giữa các ảnh. CI 95% của chênh Restormer − DRUNet đều nằm hoàn toàn trên 0, nhưng 0,08 dB (CBSD68) và
  chênh blind/non-blind (≤ 0,08 dB) nên đọc là "nhỏ", không phải kết luận mạnh về mức độ.
- **Chỉ σ = 15, 25, 50 (nằm trong dải train [0, 50])**, ảnh màu, nhiễu Gaussian tổng hợp. Không làm: ảnh xám (có checkpoint, chưa chạy), σ ngoài dải train (75...), nhiễu thật (SIDD/DND, có checkpoint `real_denoising.pth`, cần MATLAB/server đánh giá), tập train DFWB.
- **Urban100:** 51/100 ảnh chạy fp16 thay vì fp32 vì 8 GB không đủ (E16, E16b); E16c chứng minh ảnh hưởng ≈ 0 (≤ 0,0025 dB/ảnh). Ba bộ còn lại fp32 hoàn toàn. **Script test gốc không chạy được nguyên văn trên Urban100 trong 8 GB** (OOM), nên E16d chỉ kiểm chứng 3 bộ nhỏ.
- **Nguồn dữ liệu là mirror** (cszn/FFDNet cho CBSD68 + McMaster, Hugging Face cho Kodak24 và Urban100), không phải `gaussian_test.zip` của Restormer (Drive hỏng). Tính đúng đắn dựa vào việc **cả hai model đều khớp số công bố** ở cả 4 bộ; SHA-256 ảnh đã lưu.
  Kodak24 trong `Datasets/test/Kodak500_ffdnet_crop/` và Downloads còn nằm trên đĩa nhưng **không** dùng trong bảng chính.
- **Không có SSIM công bố** để đối chiếu (paper chỉ báo PSNR cho Gaussian denoising). SSIM của ta tính bằng skimage, trùng công thức `calculate_ssim` của DPIR; không có MATLAB.
- **Chi tiết nhỏ của paper:** phần văn bản của paper viết Restormer hơn DRUNet 0,37 dB và SwinIR 0,31 dB ở Urban100 σ=50, trong khi **bảng và chú thích** cho 0,41 dB và 0,20 dB (30,02 − 29,61; 30,02 − 29,82). Số đo của ta (+0,404 dB so với DRUNet) khớp bảng/chú thích, không khớp 0,37.
- **Thời gian/VRAM** đo trên GPU laptop dùng chung (có thể có tải nền), coi là ước lượng, nhất là khi chênh < 2×; không so thời gian của Restormer trên Urban100 giữa các bảng vì E16 trộn fp32/fp16. Riêng "chậm hơn 4-6×" là ở fp32 trên ba bộ nhỏ.
- **Thử nghiệm không log:** các lần chạy thử trên ≤ 12 ảnh để kiểm tra code (và lần chạy đầu phát hiện Kodak crop, Urban100 thu nhỏ) không được log vào `runs/` (như các doc trước); mọi số trong doc này đến từ attempt `valid=yes` trong `results/experiments.csv`.
- Một số điều **chưa kiểm chứng**: nguyên nhân Restormer thắng nhiều hơn ở Urban100 (mục 13.7.2, chỉ là giả thuyết); `reflect` pad cho DRUNet; so sánh với CNN hiện đại hơn DRUNet (NAFNet không có checkpoint Gaussian ở đây); lý do chính xác GFLOPs Restormer của ta (154,9) khác số trong paper.

## 13.9. File đã tạo / sửa trong P5

- Tạo: `docs/13_denoising.md`; `scripts/{denoise_models.py, test_gaussian_denoise.py, p5_denoise_eval.sh, p5_official_check.sh, p5_compare_official.py, p5_queue.sh, summarize_p5.py, p5_qualitative.py}`;
  `results/{P5_denoising.csv, P5_denoising.md, P5_paired_tests.csv, P5_drunet_padding_check.csv}`, `results/figures/P5_qualitative_sigma50.png`; `runs/E16*/`, `runs/E17*/`, `runs/E18*/` (mỗi cái có `notes.md` + attempt).
- Sửa: `baselines/README.md` (thêm DPIR, additive); `results/experiments.csv` (run.sh tự thêm 8 dòng, mỗi experiment một attempt `valid=yes`: E16, E16b, E16c, E16d, E17, E17b, E18, E18b). Không sửa code nào trong `Restormer/`, `baselines/DPIR/` hay script cũ.
- Ngoài git: dữ liệu `Restormer/Denoising/Datasets/{test,Downloads}/`, ảnh output `Restormer/Denoising/results/` và `baselines/results/E17*|E18b*/`, `baselines/DPIR/` (+`model_zoo/drunet_color.pth`), log `logs/p5_*`.
