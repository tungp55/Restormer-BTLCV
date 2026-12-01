# E16_gaussian_color_restormer_blind

## Mục đích
Đánh giá **Restormer blind** cho khử nhiễu Gaussian ảnh màu (checkpoint chính thức `gaussian_color_denoising_blind.pth`: **một model cho mọi mức nhiễu**, train σ ∈ [0, 50]) trên **CBSD68, Kodak24, McMaster, Urban100**
với σ = 15, 25, 50, và đối chiếu từng ô với **Bảng 5 của paper** (super-row trên, "single model to handle various noise levels"). Đây là nửa *denoising* của đề tài (P0-P4 mới làm deblurring); tổng hợp: `docs/13_denoising.md`,
`results/P5_denoising.{csv,md}`. Baseline cùng giao thức: E17 (DRUNet). Biến thể: E16b (non-blind), E16c (fp16), E16d (so với script gốc).

## Cài đặt
- Model/checkpoint: `scripts/denoise_models.py` (`build_denoiser('restormer_blind')`, `torch.load(weights_only=True)`, `load_state_dict(strict=True)`, SHA-256 `4e2314da...`, 26,112 M tham số, 154,88 GFLOPs @256², `LayerNorm_type: BiasFree`).
- **Giao thức = `Restormer/Denoising/test_gaussian_color_denoising.py`** (đọc từ script, không đoán): `np.random.seed(0)` cho từng ảnh rồi `img += np.random.normal(0, σ/255, shape)` (không clip), reflect-pad lên bội số của 8, **cả ảnh một lần, fp32**, clamp, `img_as_ubyte`, PNG.
  PSNR trên uint8 RGB, trung bình theo ảnh (= `evaluate_gaussian_color_denoising.py`); SSIM `skimage` 2D từng kênh (paper không công bố SSIM). Chạy bằng wrapper `scripts/test_gaussian_denoise.py` (từng ảnh một, có thời gian, có SSIM); E16d chứng minh wrapper cho **đúng từng pixel** như script gốc.
- **Urban100 + fp32 không vừa 8 GB:** 51/100 ảnh (≳ 0,7 Mpixel: 768×1024, 1024×1024, 960×1280, ...; ảnh 0,58-0,72 Mpixel còn vừa) hết bộ nhớ ở fp32 cả ảnh, nên những ảnh đó **chạy lại ở fp16 autocast** (`OOM_FALLBACK=fp16`; 153 lượt = 51 ảnh × 3 σ, cột `precision` của `per_image.csv`).
  E16c chạy toàn bộ ở fp16 để kiểm tra độ lệch. CBSD68, Kodak24, McMaster: fp32 hoàn toàn như script gốc, không có fallback.
- Dữ liệu: Kodak24 là **bản gốc 768×512** (HF `msdkhairi/kodak`), CBSD68 + McMaster từ `cszn/FFDNet`, Urban100 từ HF `eugenesiow/Urban100` (xem `docs/13_denoising.md` mục 13.1; SHA-256 ảnh: `testsets_sha256.txt` trong thư mục này).
- Lệnh (xem `command.sh`): `scripts/run.sh -n "..." -s 0 E16_gaussian_color_restormer_blind -- env MODEL=restormer_blind OOM_FALLBACK=fp16 bash scripts/p5_denoise_eval.sh` (`-s 0` là seed của nhiễu).
- Ảnh output: `Restormer/Denoising/results/E16_gaussian_color_restormer_blind/2026-12-01_07-43-49/<dataset>/<σ>/*.png` (không vào git).

## Nhận xét qua các lần chạy
- **2026-12-01_07-43-49 (ok, valid=yes, 1155 s):** 210 ảnh × 3 σ; một lần chạy, không có lần thất bại. Suy luận là xác định (seed cố định, không có phương sai theo seed của model).

| PSNR (dB) | σ=15 | σ=25 | σ=50 |
|---|---|---|---|
| CBSD68 (68): ours / paper / Δ | 34.386 / 34.39 / −0.004 | 31.775 / 31.78 / −0.005 | 28.595 / 28.59 / +0.005 |
| Kodak24 (24) | 35.440 / 35.44 / 0.000 | 33.023 / 33.02 / +0.003 | 30.002 / 30.00 / +0.002 |
| McMaster (18) | 35.551 / 35.55 / +0.001 | 33.311 / 33.31 / +0.001 | 30.287 / 30.29 / −0.003 |
| Urban100 (100) | 35.056 / 35.06 / −0.004 | 32.906 / 32.91 / −0.004 | 30.016 / 30.02 / −0.004 |

  **12/12 ô khớp số công bố trong ±0,005 dB, tức trong sai số làm tròn 2 chữ số thập phân của paper** (nên không đọc được gì hơn từ chênh lệch này). SSIM (skimage): CBSD68 0.9354 / 0.8941 / 0.8131; Kodak 0.9304 / 0.8936 / 0.8235;
  McMaster 0.9339 / 0.9057 / 0.8516; Urban100 0.9519 / 0.9308 / 0.8894.
- Thời gian forward trung bình (fp32, GPU laptop dùng chung, ước lượng): CBSD68 0,38 s, McMaster 0,62 s, Kodak 0,97 s mỗi ảnh; Urban100 1,43 s nhưng là **hỗn hợp fp32/fp16** nên không so với các bộ còn lại. VRAM đỉnh (torch allocated): 1,5 GiB (CBSD68), 3,4 GiB (Kodak), 6,5 GiB (Urban100, kể cả fp16).
- **Bài học dữ liệu (không phải lỗi của lần chạy này):** lần thử đầu trên Kodak24 dạng crop 500×500 của repo FFDNet cho số thấp hơn số công bố ~0,12 dB ở DRUNet; đã đổi sang Kodak24 gốc và kiểm chứng (E18, E18b). Mọi số ở trên dùng Kodak24 gốc.
