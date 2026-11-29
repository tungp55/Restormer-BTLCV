# E01_benchmark_speed_vram

## Mục đích
Đo tốc độ và VRAM training của Restormer full/small trên RTX 4060 8GB (xem docs/04_benchmark.md). Thời gian start/end ước lượng (migrated).

## Nhận xét qua các lần chạy
- 2026-11-29_16-07-00: Full model chỉ vừa batch 2x128 fp32; model nhỏ chạy được toàn bộ lịch progressive
