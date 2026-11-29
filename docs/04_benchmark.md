# 04. Benchmark tốc độ / VRAM trên RTX 4060 Laptop 8 GB

Đo bằng tensor ngẫu nhiên (forward + backward + AdamW step), không có dataloader.

```bash
cd ~/DiHoc/CV/BTL/Restormer
conda activate restormer
python ../scripts/benchmark_restormer.py --iters 10            # full, fp32
python ../scripts/benchmark_restormer.py --iters 10 --amp      # full, bf16 autocast
python ../scripts/benchmark_restormer.py --iters 10 --small    # dim 24, blocks [2,3,3,4]
```

Log: `logs/benchmark_*.log`.

## Kết quả (s/iter, peak VRAM)

| batch × patch | Full fp32 (26.1M) | Full bf16 | Small fp32 (3.8M) |
|---|---|---|---|
| 8 × 128 | OOM | OOM | 0.31 s, 6.2 GB |
| 5 × 160 | OOM | OOM | 0.32 s, 6.1 GB |
| 4 × 192 | OOM | OOM | 0.37 s, 7.0 GB |
| 2 × 256 | OOM | OOM | 0.37 s, 6.2 GB |
| 1 × 320 | OOM | OOM | 0.23 s, 4.8 GB |
| 1 × 384 | OOM | OOM | 0.34 s, 6.9 GB |
| 4 × 128 | OOM | 0.47 s, 6.4 GB | 0.14 s, 3.1 GB |
| 2 × 128 | 0.32 s, 6.3 GB | 0.24 s, 3.5 GB | 0.08 s, 1.6 GB |

## Nhận xét

- **Model đầy đủ chỉ train được batch 2 × 128 (fp32)** → không thể chạy progressive learning
  (patch đến 384) như paper. Paper: 8 GPU × batch 8 = 64 ảnh/iter ở 128px.
- Train đầy đủ (300k iter, effective batch 64) trên máy này: ~32 lần nhiều bước hơn so với batch 2
  → ước tính **hàng tháng**. Không khả thi.
- **Model nhỏ (dim 24, ~3.8M param) chạy được toàn bộ lịch progressive learning trên 1 GPU**,
  ~0.3 s/iter → phù hợp cho các thí nghiệm ablation (so sánh tương đối giữa các biến thể).
