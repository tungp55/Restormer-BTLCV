# 05. Chạy thử training trên subset (smoke test)

Mục đích: kiểm tra pipeline training chạy end-to-end trên 1 GPU, không nhằm đạt kết quả tốt.

## 5.1. Config

`configs/Deblurring_Restormer_smoke_sub2k.yml`, sinh ra từ `Motion_Deblurring/Options/Deblurring_Restormer.yml`, thay đổi:

| Tham số | Gốc (paper) | Smoke test |
|---|---|---|
| `num_gpu` | 8 | 1 |
| Dữ liệu train | 16 824 patch | `GoPro_sub2k` (2000 patch) |
| Dữ liệu val | 1111 crop 256 | `GoPro_sub100` (100 crop) |
| batch / patch | progressive 8→1, 128→384 | cố định 2 × 128 |
| `total_iter` | 300 000 | 3 000 |
| LR scheduler `periods` | [92000, 208000] | [1000, 2000] (3e-4 cố định 1k iter, rồi cosine về 1e-6) |
| `num_worker_per_gpu` | 8 | 4 (máy chỉ có 14 GB RAM) |
| `val_freq` / `save_checkpoint_freq` | 4000 | 500 / 1000 |

Kiến trúc giữ nguyên (dim 48, blocks [4,6,6,8], 26.1M param), loss L1, AdamW.

## 5.2. Lệnh chạy

```bash
cd ~/DiHoc/CV/BTL/Restormer
conda activate restormer
python basicsr/train.py -opt ../configs/Deblurring_Restormer_smoke_sub2k.yml --launcher none \
    > ../logs/train_smoke_sub2k.stdout.log 2>&1
tensorboard --logdir tb_logger    # xem loss/PSNR (tuỳ chọn)
```

Output:
- Log: `Restormer/experiments/Deblurring_Restormer_smoke_sub2k/train_*.log`
- Checkpoint: `Restormer/experiments/Deblurring_Restormer_smoke_sub2k/models/net_g_{1000,2000,3000,latest}.pth` (~100 MB mỗi file)

## 5.3. Kết quả

- Thời gian: **16 phút 56 giây** (0.30 s/iter, ~7.3 GB VRAM, GPU 100%).
- Mốc so sánh: PSNR của chính ảnh mờ so với ảnh nét (identity) trên 100 crop val = **26.35 dB**.

| iter | 500 | 1000 | 1500 | 2000 | 2500 | 3000 |
|---|---|---|---|---|---|---|
| Val PSNR (dB) | 26.25 | 26.33 | 26.25 | 26.45 | 26.48 | **26.50** |

## 5.4. Nhận xét

- Pipeline chạy OK trên PyTorch 2.5 + 1 GPU, không cần sửa code train.
- Model mới chỉ hơn identity **+0.15 dB**: gần như mới học được ánh xạ đồng nhất.
  Lý do: 3000 iter × batch 2 = 6 000 mẫu, so với lịch progressive của paper ≈ 11 triệu mẫu (92k·64 + 64k·40 + 48k·32 + 36k·16 + 36k·8 + 24k·8; xem [11](11_training_ablation.md)), tức ít hơn ~1 800 lần.
  Paper đạt 32.92 dB trên GoPro test.
- ⇒ Không thể train lại model đầy đủ trên máy này để đạt kết quả paper. Hướng đi:
  dùng **checkpoint pretrained** cho đánh giá định lượng, và dùng **model nhỏ** (xem `04_benchmark.md`)
  cho các thí nghiệm ablation.
