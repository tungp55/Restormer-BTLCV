# E14_gopro_small_nodwattn

## Mục đích
Một yếu tố so với E11: **MDTA không có depthwise conv 3×3 trên Q/K/V** (`ext/archs.py: RestormerNoDWAttn`; đúng một thứ bị bỏ: `Attention.qkv_dwconv` → `nn.Identity()`).
**Giữ nguyên:** attention theo kênh ("transposed", ma trận C×C toàn cục), `temperature`, số head, `Conv1×1` tạo QKV và `Conv1×1` đầu ra. **Mất:** ngữ cảnh 3×3 cục bộ trong q/k/v. Giả thuyết: phần "cục bộ" của MDTA đóng góp.
Params 3.813 M → 3.763 M (−0,051 M, −1,3%; đúng 27·dim mỗi khối, tổng 50 544); GFLOPs @256² 21.65 → 21.01 (−3,0%). Config: `configs/E14_small_noDWattn.yml`, seed 100.
Phép "bỏ hẳn attention" (phương án thứ hai trong PLAN.md) **không** làm.

```
$ diff configs/E11_small_L1.yml configs/E14_small_noDWattn.yml
< name: E11_small_L1_seed100          >  name: E14_small_noDWattn
<   type: Restormer                   >    type: RestormerNoDWAttn
```

## Nhận xét qua các lần chạy
- **`2026-12-01_04-47-32` (ok, valid=yes, 5447 s, 0,262 s/iter):** PSNR **27.307 dB**, SSIM (b) 0.8943, 3.763 M params, 21.01 GFLOPs. Val PSNR iter 20k: 28.928.
- **So với E11:** **−0.015 dB so với seed 100** (CI ghép cặp [−0.046, +0.016], 53/112 ảnh tốt hơn) và −0.167 so với seed 200; **−0.091 so với trung bình hai seed**, bằng 0.6 × seed spread và dưới ngưỡng 2σ (0.263 dB): **không phân biệt được với noise** (nằm trong khoảng hai seed E11 mở rộng thêm 0.02 dB).
  Giả thuyết "dwconv của MDTA đóng góp" **không được ủng hộ** ở quy mô này (không bác bỏ được một hiệu ứng ≲ 0.2 dB; paper báo +0.15 dB cho dwconv trên denoising σ = 50, một số cỡ này sẽ không phát hiện được ở đây).
