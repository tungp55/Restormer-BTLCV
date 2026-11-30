# E13_gopro_small_plainffn

## Mục đích
Một yếu tố so với E11: **GDFN → FFN thường** (`ext/blocks.py: PlainFFN`, lắp bằng `ext/archs.py: RestormerPlainFFN`): `conv1x1(dim→h) → GELU → conv1x1(h→dim)`, cùng độ rộng ẩn `h = int(dim·2.66)`, **không gating, không depthwise conv 3×3**.
Giả thuyết: GDFN đóng góp (Restormer paper, Bảng 7). **Số tham số đổi:** 3.813 M → **3.121 M (−0,692 M, −18,1%)**; FFN từ 1.897 M → 1.205 M (−36,5%); GFLOPs @256² 21.65 → **17.13 (−20,9%)**. Nên khác biệt PSNR gồm cả ảnh hưởng của capacity (FFN nhỏ hơn 1/3), không chỉ của thiết kế khối.
Config: `configs/E13_small_plainFFN.yml`, seed 100.

```
$ diff configs/E11_small_L1.yml configs/E13_small_plainFFN.yml
< name: E11_small_L1_seed100          >  name: E13_small_plainFFN
<   type: Restormer                   >    type: RestormerPlainFFN
```

## Nhận xét qua các lần chạy
- **`2026-12-01_03-35-19` (ok, valid=yes, 4324 s, 0,207 s/iter: nhanh hơn E11 29%):** PSNR **27.068 dB**, SSIM (b) 0.8890, 3.121 M params, 17.13 GFLOPs. Val PSNR iter 20k: 28.560 (thấp hơn cả hai seed E11 suốt quá trình train, xem `results/P3_ablation.png`).
- **So với E11:** **−0.330 dB** so với trung bình hai seed (−0.254 so với seed 100, CI ghép cặp theo ảnh [−0.307, −0.201], kém hơn ở 94/112 ảnh; −0.406 so với seed 200), SSIM −0.0061 so với seed 100.
  Độ lớn = **2.2 × seed spread** (0.152 dB) và vượt ngưỡng 2σ (0.263 dB, σ lấy từ 1 bậc tự do nên thô): **trên noise floor**, và **thấp hơn cả hai seed của E11** (27.322 / 27.474). Giả thuyết "GDFN đóng góp" **được ủng hộ**, với hai lưu ý: (1) 18% tham số đi theo cùng lúc nên không tách được "do gating/dwconv" khỏi "do capacity";
  (2) chỉ một seed cho E13.
- Hiệu quả: mất 0.33 dB (1,2%) để giảm 18,1% params, 20,9% GFLOPs và 29% thời gian/iter, nên theo "PSNR trên mỗi FLOP" FFN thường không phải lựa chọn tệ ở model nhỏ; chưa kiểm tra bằng cách tăng `dim` cho khớp params.
