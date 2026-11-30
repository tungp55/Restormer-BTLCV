# E07c_gopro_eval_nafnet_noTLC_subset112

## Mục đích
Tách đóng góp của **TLC** (Test-time Local Converter) trong số 33.71 dB của NAFNet. E07 dùng `NAFNetLocal` (TLC) như config test chính thức; E07c chạy **cùng checkpoint, cùng giao thức, nhưng NAFNet thường** (pooling toàn cục trong SCA).
Chạy trên **tập con 112 ảnh của E05** (`runs/E05_gopro_tile_sweep/subset_files.txt`, mỗi ảnh thứ 10), để so ghép cặp với E07 và E04/E05 trên đúng các ảnh đó. Là thí nghiệm bổ sung, không nằm trong kế hoạch ban đầu của P1.

## Cài đặt
`scripts/run.sh -n "..." E07c_gopro_eval_nafnet_noTLC_subset112 -- env MODEL=nafnet TLC=0 PRECISION=fp16 FILE_LIST=<subset_files.txt> bash scripts/baseline_gopro_eval.sh`: full-frame, fp16, **không TLC**, inference và đánh giá chỉ trên 112 ảnh.
Ảnh: `baselines/results/E07c_gopro_eval_nafnet_noTLC_subset112/2026-11-30_09-29-00/GoPro/`. Số paper trong `*_delta_vs_paper` là của cả test set, không so với tập con.

## Nhận xét qua các lần chạy
- **2026-11-30_09-29-00 (ok, valid=yes, 154 s):** 112 ảnh.

| 112 ảnh (E05) | PSNR | SSIM (b) |
|---|---|---|
| NAFNet **không TLC** fp16 (E07c) | **32.999** | 0.9617 |
| NAFNet TLC fp16 (E07, cùng 112 ảnh) | 33.547 | 0.9649 |
| NAFNet TLC fp32 (E07d) | 33.547 | 0.9649 |
| Restormer full-frame fp16 (E04) | 32.828 | 0.9602 |
| Restormer tile 384/64 fp32 (E05, tốt nhất) | 33.504 | 0.9642 |
| MPRNet full-frame fp16 (E06) | 32.512 | 0.9567 |

- **TLC cho NAFNet +0.549 dB** (E07 − E07c; 95% CI [+0.402, +0.695]; tốt hơn ở 97/112 ảnh; p_t = 3e-11; trung vị chỉ +0.239 nên gain tập trung ở một số ảnh, lớn nhất `GOPR0881_11_01-000240` +4.11, `GOPR0854_11_00-000077` +3.13; ngược lại `GOPR0384_11_05-004081` −1.40).
  Không có TLC, NAFNet vẫn hơn Restormer full-frame **+0.171 dB** (CI [+0.100, +0.241], 89/112 ảnh, p = 5e-6) (MPRNet full-frame: 32.512 trên cùng 112 ảnh); **kém Restormer tile 384/64 −0.506 dB** (CI [−0.651, −0.361]).
  Tức khoảng cách NAFNet − Restormer trong bảng chính (+0.79 dB) phần lớn đến từ TLC, và so với Restormer *cũng dùng thống kê cục bộ* (tile 384) thì NAFNet-TLC chỉ hơn +0.043 dB (CI [−0.013, +0.099], không phân biệt được).
  **Đây là mô tả tương quan, chưa phải kết luận nhân quả**: tile 384 được chọn là tốt nhất trên chính tập con này (lạc quan cho Restormer), và tile của Restormer đồng thời trộn các cửa sổ chồng lấn (xem E05) trong khi TLC chỉ đổi phép pooling.
- Chi phí TLC: 0,54 → 0,66 s/ảnh (+22%) (E07c vs E07, đo trên các lần chạy khác nhau, ước lượng), VRAM không đổi.
