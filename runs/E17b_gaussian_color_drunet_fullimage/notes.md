# E17b_gaussian_color_drunet_fullimage

## Mục đích
Kiểm tra giao thức suy luận của DRUNet. E17 dùng giao thức **chính thức của DPIR** (`test_onesplit`: 4 góc phần tư chồng lấn, mỗi góc là bội của 64 px, không cần pad). Restormer thì chạy cả ảnh một lần sau khi reflect-pad lên bội của 8.
E17b chạy DRUNet theo kiểu Restormer: **cả ảnh một lần**, `replicate`-pad lên bội của 8 (= `utils_model.test_pad(modulo=8)` của DPIR), để biết số của DRUNet có phụ thuộc vào cách suy luận không (và để không ai nghi ngờ ta làm yếu baseline).

## Cài đặt
- `scripts/p5_denoise_eval.sh` với `MODEL=drunet DRUNET_MODE=full`; mọi thứ khác như E17. Ảnh output: `baselines/results/E17b_gaussian_color_drunet_fullimage/2026-12-01_08-47-59/`.

## Nhận xét qua các lần chạy
- **2026-12-01_08-47-59 (ok, valid=yes, 446 s):** cả ảnh một lần **không tốt hơn** `onesplit` (chênh dương lớn nhất trên một ảnh: +0.003 dB) và **kém hơn đáng kể khi ảnh phải pad**:

| E17b − E17 (dB, PSNR từng ảnh) | σ=15 | σ=25 | σ=50 |
|---|---|---|---|
| ảnh có H, W đều chia hết cho 8 (99 ảnh: toàn bộ Kodak 24, 75 ảnh Urban100) | −0.0001 (−0.002..+0.001) | −0.0003 | −0.0001 (−0.002..+0.003) |
| ảnh phải pad (111 ảnh: toàn bộ CBSD68 481×321 và McMaster 500×500, 25 ảnh Urban100) | −0.079 (−0.680..−0.001) | −0.131 (−1.182..−0.003) | **−0.251 (−2.041..−0.005)** |

  Theo bộ: CBSD68 −0.105 / −0.172 / −0.330 dB (σ = 15 / 25 / 50), McMaster −0.064 / −0.108 / −0.211, Urban100 −0.005 / −0.009 / −0.017, **Kodak ±0.000** (768×512, không cần pad).
  → Khi không cần pad, cả ảnh một lần **giống hệt** `onesplit` (≤ 0.003 dB): việc cắt/ghép góc phần tư không đổi gì (trường nhận cảm hữu hiệu của DRUNet nhỏ hơn 64 px). **Mọi chênh lệch đến từ bước pad `replicate`** (lặp lại 4-7 hàng/cột nhiễu ở mép dưới/phải, càng hại khi σ lớn),
  chứ không phải do "thấy cả ảnh". Đây là lý do **E17 (không bao giờ pad) là số đúng để so với paper** và là baseline mạnh nhất có thể: số công bố của DRUNet khớp E17, không khớp E17b ở CBSD68/McMaster. Chưa thử `reflect` pad cho DRUNet (không cần cho kết luận).
