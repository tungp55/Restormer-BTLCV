# E18_kodak500crop_restormer_blind

## Mục đích
Kiểm tra dữ liệu: bộ `Kodak24` trong repo `cszn/FFDNet` (`testsets/Kodak24`) là **crop giữa 500×500** của ảnh Kodak gốc 768×512 (đã kiểm trên `kodim01`: ảnh crop khớp từng pixel với cửa sổ 500×500 của ảnh gốc tại (y=6, x=134), tức đúng chính giữa).
Bảng chính của P5 dùng **bản gốc** (HF `msdkhairi/kodak`) vì chỉ bản gốc khớp số công bố. E18 (Restormer blind) và E18b (DRUNet) ghi lại số trên bản crop để chứng minh điều đó.

## Cài đặt
- `scripts/p5_denoise_eval.sh` với `MODEL=restormer_blind DATASETS=Kodak500_ffdnet_crop` (thư mục `Restormer/Denoising/Datasets/test/Kodak500_ffdnet_crop/`, 24 ảnh 500×500). Ảnh output: `Restormer/Denoising/results/E18_kodak500crop_restormer_blind/2026-12-01_08-55-26/`.

## Nhận xét qua các lần chạy
- **2026-12-01_08-55-26 (ok, valid=yes, 68 s):** PSNR 35.324 / 32.909 / 29.861 (σ = 15 / 25 / 50) trên bản crop, so với **35.440 / 33.023 / 30.002** trên bản gốc (E16) và số công bố 35.44 / 33.02 / 30.00: **thấp hơn 0.114-0.140 dB**.
  Cùng hiện tượng với DRUNet (E18b: −0.119 / −0.119 / −0.149), nên khoảng cách Restormer − DRUNet trên bản crop (+0.132 / +0.133 / +0.141) gần như không đổi so với bản gốc (+0.128 / +0.128 / +0.133). Chỉ **mức tuyệt đối** sai, không phải độ lệch giữa hai model.
  Nếu dùng nhầm bản crop, ta sẽ kết luận (sai) rằng cả hai model đều không tái lập được số của paper ở Kodak24.
