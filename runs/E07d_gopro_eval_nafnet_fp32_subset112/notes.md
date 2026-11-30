# E07d_gopro_eval_nafnet_fp32_subset112

## Mục đích
Kiểm tra **fp16 autocast không làm lệch kết quả của NAFNet**: số công bố của NAFNet là fp32; E07 chạy fp16 để cùng giao thức với E04/E06. E07d chạy **NAFNet + TLC, full-frame, fp32** (đúng giao thức test của NAFNet)
trên tập con 112 ảnh của E05 để so ghép cặp với E07 trên đúng các ảnh đó. (NAFNet fp32 full-frame chỉ cần ~2 GiB nên vừa 8 GB; MPRNet và Restormer thì không, nên không kiểm tra được cho hai model này ở full-frame.)

## Cài đặt
`scripts/run.sh -n "..." E07d_gopro_eval_nafnet_fp32_subset112 -- env MODEL=nafnet TLC=1 PRECISION=fp32 FILE_LIST=<subset_files.txt> bash scripts/baseline_gopro_eval.sh`.
Ảnh: `baselines/results/E07d_gopro_eval_nafnet_fp32_subset112/2026-11-30_09-31-36/GoPro/`.

## Nhận xét qua các lần chạy
- **2026-11-30_09-31-36 (ok, valid=yes, 189 s):** 112 ảnh. PSNR **33.5475** (E07 fp16 trên cùng 112 ảnh: 33.5472), SSIM (b) 0.9649 (như E07).
- **fp16 − fp32 (ghép cặp, 112 ảnh): −0.0003 dB** (95% CI [−0.0006, +0.0001]; p = 0.11), chênh lớn nhất trên một ảnh 0.006 dB → **fp16 không ảnh hưởng đáng kể tới số của NAFNet**, và số E07 (33.710) so với số fp32 công bố (33.7103) khớp tới 0.0003 dB.
- fp32 chậm hơn: 0,83 s/ảnh (so với 0,66 s của E07 trên 1111 ảnh), VRAM torch 2,01 GiB allocated, `nvidia-smi` 3169 MiB (fp16: 2613 MiB).
- Kết quả này nhất quán với E05 (Restormer tile 720: fp16 = fp32 tới 0.0005 dB): với các model này fp16 autocast là an toàn về số học, chỉ đổi tốc độ và bộ nhớ.
