# 00. Quy ước lưu log và thí nghiệm

## Khái niệm

- **Experiment** `E<số>_<task>_<mô tả>` (ví dụ `E05_gopro_small_freqloss`): *định nghĩa* một thí nghiệm,
  gồm mục đích, config và lệnh chạy. Số tăng dần, không dùng lại.
- **Attempt**: mỗi lần thực thi một experiment, thư mục đặt tên theo thời điểm bắt đầu
  `YYYY-mm-dd_HH-MM-SS`. **Không bao giờ ghi đè** lần chạy cũ.

Tên có thể có một chữ cái thường sau số (`E07b_model_complexity`) cho thí nghiệm phụ của `E07`.

Thay đổi config hoặc phương pháp → tạo **experiment mới**. Chạy lại cùng config (sau khi crash, sửa bug,
resume, hoặc đổi seed) → **attempt mới** trong cùng experiment.

## Cấu trúc

```
runs/<EXP_ID>/
├── notes.md                  # mục đích + nhận xét qua các lần chạy (viết tay)
├── <attempt>/
│   ├── command.sh            # cwd + lệnh chính xác
│   ├── config.yml            # snapshot config (nếu có)
│   ├── env.txt               # ngày, host, GPU, driver, torch, git hash, diff Restormer, pip freeze
│   ├── meta.json             # start, end, duration_s, status, exit_code, seed, resume_from, note
│   ├── stdout.log            # mỗi dòng có prefix [YYYY-mm-dd HH:MM:SS]
│   ├── metrics.json          # (do lệnh tự ghi) kết quả cuối, JSON phẳng
│   └── per_image.csv         # (tuỳ chọn) metric từng ảnh
└── latest -> <attempt>
results/experiments.csv       # 1 dòng = 1 attempt (tự append)
```

Cột trong `experiments.csv`: `exp_id, attempt, start, end, duration_s, status (ok/failed/interrupted),
exit_code, valid, seed, resume_from, metrics, note, run_dir`.

- `valid` mặc định là `yes` nếu chạy ok, `no` nếu không. **Chỉ những attempt `valid=yes` mới được đưa vào báo cáo.**
  Nếu một attempt ok nhưng sai (bug phát hiện sau) → sửa tay thành `no` và ghi lý do vào `notes.md`.
- Chạy nhiều seed → mỗi seed một attempt (`-s`), báo cáo dạng mean ± std.
- Resume training → attempt mới với `-r <attempt cũ>`. Checkpoint và tensorboard vẫn nằm chung
  `Restormer/experiments/<name>/`, nên đường cong liền mạch.

## Cách chạy

```bash
conda activate restormer
cd ~/DiHoc/CV/BTL
scripts/run.sh [-C workdir] [-c config.yml] [-n "ghi chú"] [-s seed] [-r attempt_cũ] <EXP_ID> -- <lệnh ...>
```

Ví dụ:

```bash
scripts/run.sh -C Restormer -c configs/X.yml -n "small model, L1+FFT" -s 0 \
    E05_gopro_small_freqloss -- python basicsr/train.py -opt ../configs/X.yml --launcher none
```

Lệnh bên trong có biến môi trường `$RUN_DIR` (thư mục attempt) để tự ghi `metrics.json` / `per_image.csv`.

## Dữ liệu nặng (không vào git)

- Checkpoint và tensorboard: `Restormer/experiments/<name>/`, `Restormer/tb_logger/`
- Ảnh output: `Restormer/<Task>/results/<EXP_ID>/` (ghi đường dẫn vào `notes.md`); của baseline: `baselines/results/<EXP_ID>/<attempt>/`
- `logs/`: log thô của các bước cài đặt và tải dữ liệu

## Git

Repo `BTL/` chỉ track `README.md`, `instruction.txt`, `docs/ scripts/ configs/ ext/ runs/ results/ patches/ report/` và `baselines/README.md`. Các repo bên thứ ba
(`Restormer/`, `image-deblurring/`, `baselines/*`) bị ignore. Thay đổi trong Restormer được lưu dưới dạng:

```bash
git -C Restormer diff > patches/restormer_local_changes.patch     # cập nhật mỗi khi sửa code Restormer
# tái lập: git clone https://github.com/swz30/Restormer && cd Restormer \
#          && git checkout $(cat ../patches/restormer_upstream_commit.txt) && git apply ../patches/restormer_local_changes.patch
```

E01 và E02 được chạy trước khi có `run.sh`, nên đã được chuyển vào cấu trúc này thủ công (`"migrated": true` trong `meta.json`).
