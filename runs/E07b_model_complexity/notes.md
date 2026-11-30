# E07b_model_complexity

## Mục đích
Số tham số và GFLOPs (đầu vào 1×3×256×256) của ba model so sánh ở P1: Restormer (cấu hình motion deblurring), MPRNet, NAFNet-width64. Dùng cho cột "Params / GFLOPs" của bảng P1 (`results/P1_baselines_gopro.csv`).

## Cài đặt
- `scripts/model_complexity.py` (qua `scripts/run.sh`, chạy **trên GPU**): kiến trúc dựng bằng `scripts/baseline_models.py` (trọng số ngẫu nhiên, FLOPs không phụ thuộc trọng số), đếm bằng `torch.utils.flop_counter.FlopCounterMode`
  (conv, matmul/bmm/einsum, attention; không tính phép theo từng phần tử như kích hoạt, norm, softmax, `cumsum` của TLC). Bộ đếm tính 1 multiply-add = 2 FLOPs; paper (Restormer, MPRNet, NAFNet; fvcore/thop) gọi **một multiply-add là một "FLOP"**
  nên chia đôi để so được. NAFNet đếm ở dạng thường (không TLC): TLC chỉ thêm phép cộng dồn, không đổi conv/matmul.
- **Không chạy đếm FLOPs trên CPU** với Restormer ở 256×256 (ptflops trên CPU đã dùng > 4,6 GB RAM và bị OOM-kill trên máy 14 GB).
- Lệnh: `scripts/run.sh -n "..." E07b_model_complexity -- python scripts/model_complexity.py`.

## Nhận xét qua các lần chạy
- **2026-11-30_08-12-01 (ok, valid=yes, 3 s):**

| Model | Params (M) | GFLOPs @ 256×256 |
|---|---|---|
| Restormer | 26.127 | 154.88 |
| MPRNet | 20.127 | 759.41 |
| NAFNet-w64 | 67.889 | 63.05 |

- Đối chiếu với `fvcore` ở bước chuẩn bị (không log): Restormer 154.88, MPRNet 760.0, NAFNet 63.09 GFLOPs, khớp bộ đếm của torch.
- **Restormer 154.9 so với ~140 GFLOPs trong paper** được coi là **khác quy ước/công cụ đếm** (nguyên nhân chính xác chưa xác định, ví dụ cách tính matmul của attention hoặc các phép phụ), không phải khác kiến trúc: số tham số 26.13 M khớp paper và hai bộ đếm độc lập (torch, fvcore) cho cùng 154.88.
  Khi so với số công bố, ghi rõ "đếm bằng FlopCounterMode / fvcore, 1 MAC = 1 FLOP". Số của ba model dưới cùng một bộ đếm nên so với nhau được.
