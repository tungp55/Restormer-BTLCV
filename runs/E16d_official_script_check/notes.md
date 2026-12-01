# E16d_official_script_check

## Mục đích
Chứng minh wrapper `scripts/test_gaussian_denoise.py` (dùng cho E16, E16b, E17...) **thực hiện đúng giao thức của repo Restormer**: chạy **nguyên văn, không sửa** `Restormer/Denoising/test_gaussian_color_denoising.py` và
`evaluate_gaussian_color_denoising.py`, rồi so **từng pixel** các PNG của chúng với PNG của wrapper (E16 blind, E16b non-blind).

## Cài đặt
- Lệnh (xem `command.sh`, `-C Restormer/Denoising`): `scripts/run.sh -C Restormer/Denoising -n "..." E16d_official_script_check -- bash ../../scripts/p5_official_check.sh`.
  Script test gốc: `--model_type blind --sigmas 15,25,50` và `--model_type non_blind --sigmas 25` (một σ, vì lỗi YAML ở E16b), `fp32`, cả ảnh, `nn.DataParallel` trên 1 GPU.
- **Chỉ CBSD68, Kodak24, McMaster** được đưa cho script gốc (thư mục symlink tạm): script gốc chạy cả ảnh ở fp32, không vừa GPU 8 GB cho phần lớn Urban100. Hệ quả có chủ đích: `evaluate_gaussian_color_denoising.py` in đủ 9 (blind) + 3 (non-blind)
  con số rồi **dừng bằng `AssertionError: Predicted files not found` ở Urban100** (không có output Urban100): đó là hành vi mong đợi, được chấp nhận (script driver không dùng `set -e`, lỗi của `evaluate` không làm hỏng attempt), không phải lỗi của lần chạy. Hai file `official_eval_{blind,nonblind}.txt` giữ nguyên output.
- Ảnh của script gốc ở `Restormer/Denoising/results/Gaussian_Color_Denoising/{blind,non_blind}/<dataset>/<σ>/` (McMaster được script gốc lưu `.tif`).

## Nhận xét qua các lần chạy
- **2026-12-01_08-31-57 (ok, valid=yes, 276 s):** **440/440 ảnh giống hệt từng pixel** (max |chênh| = 0; 330 ảnh blind = 110 ảnh × 3 σ, 110 ảnh non-blind σ=25), PSNR tính lại từ PNG gốc bằng `utils.calculate_psnr` trùng với wrapper (chênh ≤ 5e-5 dB, do làm tròn 4 chữ số).
  Số của script `evaluate` chính thức: blind CBSD68 34.386160 / 31.775309 / 28.594673, Kodak 35.439562 / 33.022798 / 30.001464, McMaster 35.550929 / 33.311421 / 30.286690; non-blind σ=25: 31.786471 / 33.044181 / 33.344953.
  Kết luận: wrapper = giao thức chính thức (bao gồm seed, nhiễu, padding, lượng tử hoá, PSNR); riêng phần fp32 cả ảnh được kiểm chứng ở 3 bộ nhỏ, Urban100 dựa vào E16c (fp16) cho phần không vừa bộ nhớ.
