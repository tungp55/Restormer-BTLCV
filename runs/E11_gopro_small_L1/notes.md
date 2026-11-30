# E11_gopro_small_L1

## Mục đích
Mốc so sánh của P3 và **ước lượng độ dao động giữa các seed** (noise floor): Restormer nhỏ (dim 24, blocks [2,3,3,4], refinement 2; 3.813 M params, 21.65 GFLOPs @256²), loss L1, train trên **toàn bộ 16 824 patch GoPro**, crop 128, batch 8,
**20 000 iter**, AdamW 3e-4 (6k iter) → cosine 1e-6 (14k iter), 1 GPU. Hai seed (100, 200) = hai attempt của experiment này. E12-E14 so với E11 (seed 100 là seed của cả E12-E14). Mô tả đầy đủ: `docs/11_training_ablation.md`.
Đánh giá: checkpoint iter 20 000, **full-frame fp16, 112 ảnh** (tập con E05), như E04/E05.

## Cài đặt
- Config: `configs/E11_small_L1.yml` (seed 100, `name: E11_small_L1_seed100`), `configs/E11_small_L1_seed200.yml` (chỉ khác `name` và `manual_seed`: 200).
- Lệnh (qua `scripts/p3_queue.sh`): `scripts/run.sh -C Restormer -c configs/<cfg>.yml -s <seed> E11_gopro_small_L1 -- bash ../scripts/p3_train_eval.sh ../configs/<cfg>.yml`.
- Checkpoint: `Restormer/experiments/E11_small_L1_seed{100,200}/models/net_g_{2000,...,20000,latest}.pth`; tensorboard `Restormer/tb_logger/<name>/`; ảnh output `Restormer/Motion_Deblurring/results/E11_gopro_small_L1/<attempt>/GoPro/`.
- Trong attempt: `loss_curve.csv` (loss mỗi 100 iter, val PSNR mỗi 2000 iter), `train_summary.json`, `train_logs/` (log gốc basicsr), `metrics.json` (PSNR, SSIM, params, GFLOPs, tóm tắt train), `per_image.csv`.

## Nhận xét qua các lần chạy
| Attempt | Seed | Thời gian | PSNR (dB) | SSIM (b) | SSIM (a) | Val PSNR iter 20k (100 crop 256) | Loss L1 cuối (TB 10 batch) |
|---|---|---|---|---|---|---|---|
| `2026-11-30_22-33-17` | 100 | 6091 s (1 h 41; train 5944 s, 0,290 s/iter) | **27.322** | 0.8951 | 0.8417 | 28.964 | 0.0222 |
| `2026-12-01_00-14-56` | 200 | 6008 s | **27.474** | 0.8971 | 0.8451 | 29.218 | 0.0213 |

- Cả hai ok, valid=yes. Ảnh mờ gốc trên 112 ảnh: 25.488 dB (SSIM(b) 0.8583); Restormer đầy đủ pretrained (E05 full-frame fp16): 32.828 dB. Model nhỏ 20k iter hơn ảnh mờ +1.84 / +1.99 dB, kém model paper ~5.4 dB (≈ 70 lần ít mẫu train, model nhỏ hơn 7 lần).
- **Seed spread = 0.152 dB** (mean 27.398, s = |a−b|/√2 = 0.107 dB với **1 bậc tự do**, nên chỉ là số thô; SSIM chênh 0.0020). Hai seed khác nhau **có hệ thống** chứ không phải nhiễu từng ảnh: seed 200 tốt hơn ở **97/112 ảnh (86,6%)**, chênh ghép cặp +0.152 dB, CI 95% theo ảnh [+0.114, +0.189].
  Vì vậy CI ghép cặp theo ảnh **không** phải là noise floor: nó chỉ thể hiện dao động theo ảnh của tập test, không có dao động giữa các lần train. Trên validation crop khoảng cách còn lớn hơn (28.964 vs 29.218 = 0.254 dB).
- Dùng làm noise floor: một khác biệt đơn lẻ giữa hai run dưới khoảng 0.15-0.25 dB không đủ để kết luận gì (xem E12-E14 và `docs/11_training_ablation.md`).
- **Sự cố parser (không ảnh hưởng train/đánh giá):** lần đầu `scripts/p3_loss_curve.py` không đọc được các dòng log có iter ≥ 1000 (basicsr in số có dấu phẩy: `iter: 1,800`; smoke test chỉ đến 600 iter nên không phát hiện). Với attempt `2026-11-30_22-33-17`, `loss_curve.csv`, `train_summary.json` và các khóa train trong `metrics.json`
  (`train_iters`, `l_pix_last1000`, `val_psnr_last`, ...) bị sai (chỉ đến iter 900) và **đã được tính lại từ log gốc đã lưu** (`train_logs/`) sau khi sửa parser, bằng lệnh `python scripts/p3_loss_curve.py Restormer/experiments/E11_small_L1_seed100 --out <attempt>` rồi gộp lại vào `metrics.json` (bước này **không qua `run.sh`**, chạy được lại).
  PSNR/SSIM/per_image không bị ảnh hưởng (do bước đánh giá tạo ra). Attempt thứ hai và E12-E14 chạy với parser đã sửa.
- Tốc độ đúng như smoke test: 0,290 s/iter ⇒ 20 000 iter ≈ 1 h 39.
