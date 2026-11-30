# E12_gopro_small_L1_fft

## Mục đích
Một yếu tố so với E11: loss **L1 → L1 + 0.1 · FFT loss** (`ext/losses.py: L1FFTLoss`; L1 trên phần thực và ảo của `torch.fft.rfft2`, trọng số 0.1; làm theo "frequency reconstruction loss" của MIMO-UNet, Cho et al. ICCV 2021, dùng lại bởi DeepRFT, Mao et al. AAAI 2023;
MPRNet/NAFNet không có FFT loss). Giả thuyết: blur làm mất tần số cao, L1 thiên về tần số thấp ⇒ loss tần số giúp khôi phục cạnh. Config: `configs/E12_small_L1_fft.yml`, seed 100 (cùng seed, cùng thứ tự dữ liệu, cùng khởi tạo với E11 seed 100).

```
$ diff configs/E11_small_L1.yml configs/E12_small_L1_fft.yml
< name: E11_small_L1_seed100          >  name: E12_small_L1_fft
<     type: L1Loss                    >      type: L1FFTLoss
<     reduction: mean                 >      fft_weight: 0.1
```

## Nhận xét qua các lần chạy
- **`2026-12-01_01-55-12` (ok, valid=yes, 6000 s, 0,290 s/iter: loss FFT không làm chậm train):** PSNR **27.401 dB**, SSIM (b) 0.8955, params 3.813 M, 21.65 GFLOPs (như E11). Val PSNR iter 20k: 29.123.
- **So với E11:** +0.078 dB so với seed 100 (ghép cặp theo ảnh CI [+0.033, +0.123], tốt hơn ở 67/112 ảnh) **nhưng −0.074 dB so với seed 200** (CI [−0.118, −0.029]; E12 nằm **giữa hai seed của E11**: 27.322 < 27.401 < 27.474);
  so với trung bình hai seed: **+0.002 dB**, rất nhỏ so với seed spread 0.152 dB (|Δ| / spread = 0.01). **Không phân biệt được với noise.** Giả thuyết "FFT loss giúp" **không được ủng hộ** ở thiết lập này (không bị bác bỏ cho mọi cấu hình, xem giới hạn dưới).
- **Cảnh báo về cách chuẩn hoá (quan trọng khi đọc kết quả):** `rfft2` mặc định không chia (`norm='backward'`, như MIMO-UNet/DeepRFT) nên số hạng FFT **lớn hơn nhiều** L1: log `[L1FFTLoss]` (mỗi 100 iter) cho tỷ số `0.1·FFT / L1` = 3.1-8.4 suốt quá trình (trung vị 5.8; đầu 4.99, trung bình 2000 iter cuối 6.2), tức gradient chủ yếu đến từ số hạng tần số;
  `l_pix` trong log (L1 + 0.1·FFT, cuối ≈ 0.161) không so sánh được với E11; cột `l1` trong `loss_curve.csv` là số hạng L1 riêng (cuối 0.0225, so với E11 0.0222: tương đương). Với `norm='ortho'` tỷ số sẽ ≈ 0.1 (loss gần như L1): **chưa chạy** (không nằm trong kế hoạch).
- Giới hạn: một seed, một trọng số (0.1), một cách chuẩn hoá, 20k iter (model chưa hội tụ, xa paper 300k iter); với noise floor 0.15 dB chỉ phát hiện được hiệu ứng ≳ 0.3 dB.
