# E18b_kodak500crop_drunet

## Mục đích
Như E18 nhưng với **DRUNet** (xem `runs/E18_kodak500crop_restormer_blind/notes.md`): số của DRUNet trên Kodak24 dạng crop 500×500 của repo FFDNet.

## Cài đặt
- `scripts/p5_denoise_eval.sh` với `MODEL=drunet DATASETS=Kodak500_ffdnet_crop` (giao thức `onesplit` chính thức như E17). Ảnh output: `baselines/results/E18b_kodak500crop_drunet/2026-12-01_08-56-35/`.

## Nhận xét qua các lần chạy
- **2026-12-01_08-56-35 (ok, valid=yes, 30 s):** PSNR 35.192 / 32.776 / 29.720 (σ = 15 / 25 / 50) trên bản crop, so với **35.312 / 32.895 / 29.869** trên bản gốc (E17) và số công bố 35.31 / 32.89 / 29.86: thấp hơn 0.119-0.149 dB.
  Đây chính là phát hiện lúc thử nghiệm đầu (35.19 / 32.78 / 29.72, không log) khiến ta nghi và đổi sang Kodak24 gốc.
