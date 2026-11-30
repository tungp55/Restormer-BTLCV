# E11a_p3_smoke_test

## Mục đích
Chạy thử ngắn (400-600 iter) **trước khi** bắt đầu các run 2 giờ của P3 (E11-E14), để một lỗi code/config không làm mất một slot 2 giờ, và để đo it/s. **Không phải kết quả**: mọi attempt ở đây
được đặt `valid=no` trong `results/experiments.csv` (không đưa vào báo cáo; `summarize_p3.py` bỏ qua vì `exp_id` khác).
Mỗi attempt chạy toàn bộ pipeline thật `scripts/p3_train_eval.sh` với `SMOKE_ITERS=400` (lịch rút gọn bằng `scripts/p3_smoke_config.py`, tên `smoke_<name>` để thư mục `experiments/` riêng,
đánh giá chỉ trên 4 ảnh đầu của tập con E05) cho từng cấu hình: train → loss curve → đánh giá full-frame fp16 → params/GFLOPs.

## Nhận xét qua các lần chạy
| Attempt | Cấu hình | Iter | s/iter (trung vị) | Params (M) | GFLOPs@256 | Kết quả |
|---|---|---|---|---|---|---|
| `2026-11-30_22-18-46` | E11 (L1, Restormer nhỏ) | 400 | 0.2865 | 3.813 | 21.65 | ok |
| `2026-11-30_22-21-33` | E12 (L1 + 0.1 FFT) | 400 | 0.2895 | 3.813 | 21.65 | ok; số hạng FFT có trọng số = 4.6-6.7 × số hạng L1 (xem `docs/11_training_ablation.md`) |
| `2026-11-30_22-24-09` | E13 (GDFN → FFN thường) | 400 | 0.2060 | 3.121 | 17.13 | ok |
| `2026-11-30_22-26-08` | E14 (MDTA không dwconv) | 400 | 0.2620 | 3.763 | 21.01 | ok |
| `2026-11-30_22-29-02` | E11, **thử resume phần 1**: 600 iter, bị `pkill` sau checkpoint iter 300 | ~400 | | | | `failed` (exit 143, cố ý) |
| `2026-11-30_22-30-54` | E11, **thử resume phần 2**: chạy lại đúng lệnh cũ (`-r 2026-11-30_22-29-02`) | 600 | 0.29 | 3.813 | 21.65 | ok: log ghi `Resuming training from epoch: 0, iter: 300`, LR liên tục (1.4e-4 ở iter 400), `n_resumes=1` |

- Tốc độ thật (có dataloader 4 worker, `data_time` ≈ 0.001 s nên GPU là nút cổ chai) khớp E01 (0.31 s/iter, random tensor): E11 ≈ 0.287 s/iter ⇒ 20 000 iter ≈ **1 giờ 36 phút**; E12 ≈ 1 h 37; E13 ≈ 1 h 09; E14 ≈ 1 h 27. ⇒ chọn đúng **20k iter** của kế hoạch (≈ 2 h/run tính cả validation, đánh giá).
- Sau smoke test đã xoá `Restormer/experiments/smoke_*` và `Restormer/tb_logger/smoke_*` (không phải kết quả); log/loss curve của từng attempt vẫn nằm trong thư mục attempt.
- PSNR sau 400 iter (27.7-27.85 dB trên 4 ảnh) chưa nói lên điều gì (xấp xỉ ảnh mờ gốc); chỉ dùng để kiểm tra pipeline.
