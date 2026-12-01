# Restormer cho khử mờ chuyển động và khử nhiễu: tái lập, baseline, ablation, phân tích

Bài tập lớn môn Thị giác máy tính — đề tài **Image Denoising and Deblurring using Transformer-based Image Restoration**
([Restormer, CVPR 2022](https://github.com/swz30/Restormer)). Phần đã làm: **motion deblurring trên GoPro** (tái lập, baseline, ablation có train, phân tích) và **Gaussian color denoising** (tái lập + baseline DRUNet, chỉ đánh giá).

| | |
|---|---|
| Sinh viên | Phạm Quang Tùng |
| Môn học / lớp | Thị giác máy tính / Khoa học máy tính 37 |
| Repo | https://github.com/tungp55/Restormer-BTLCV (nhánh `btl`) |

Toàn bộ chạy trên **một GPU laptop RTX 4060 8 GB, RAM 14 GB**. Mọi con số trong tài liệu đều truy được tới `metrics.json` / `per_image.csv` của một lần chạy (`runs/`) và dòng tương ứng trong `results/experiments.csv`.

## 1. Kết quả chính

GoPro test, **1111 ảnh 1280×720**, full-frame, fp16 autocast, cùng một bộ đánh giá (PSNR kiểu MATLAB trên uint8 RGB; SSIM (b) = `basicsr` 3D ≈ MATLAB). Nguồn: `results/P1_baselines_gopro.{csv,md}`.

| Model | PSNR (dB) | SSIM | Công bố (PSNR / SSIM) | Params (M) | GFLOPs @256² | s/ảnh |
|---|---|---|---|---|---|---|
| MPRNet (E06) | 32.658 | 0.9589 | 32.66 / 0.959 | 20.13 | 759.4 | 1.87 |
| **Restormer** (E04, checkpoint của tác giả) | **32.918** | **0.9611** | 32.92 / 0.961 | 26.13 | 154.9 | 1.41 |
| NAFNet-w64 + TLC (E07) | **33.710** | 0.9668 | 33.69 / 0.967 | 67.89 | 63.0 | 0.66 |
| (ảnh mờ, identity) | 25.640 | 0.8597 | | | | |

Ba model đều khớp số công bố trong ≤ 0.02 dB. Thời gian là ước lượng trên GPU dùng chung.

Gaussian color denoising, PSNR (dB) σ = 15 / 25 / 50, cùng ảnh nhiễu (seed 0). Nguồn: `results/P5_denoising.{csv,md}`, [`docs/13`](docs/13_denoising.md).

| Bộ test | DRUNet (E17) | **Restormer blind** (E16) | Restormer − DRUNet |
|---|---|---|---|
| CBSD68 (68) | 34.30 / 31.69 / 28.51 | **34.39 / 31.78 / 28.59** | +0.08 / +0.08 / +0.09 |
| Kodak24 (24) | 35.31 / 32.89 / 29.87 | **35.44 / 33.02 / 30.00** | +0.13 / +0.13 / +0.13 |
| McMaster (18) | 35.41 / 33.15 / 30.08 | **35.55 / 33.31 / 30.29** | +0.15 / +0.17 / +0.20 |
| Urban100 (100) | 34.83 / 32.61 / 29.61 | **35.06 / 32.91 / 30.02** | +0.23 / +0.30 / +0.40 |

Restormer khớp Bảng 5 của paper trong ±0.005 dB (DRUNet ±0.017 dB); thắng 626/630 cặp ảnh–σ, nhưng chậm hơn ~4–6× và tốn VRAM hơn ~7–10× (fp32).

Thí nghiệm thay đổi tham số / thành phần (chi tiết trong báo cáo):

| Thí nghiệm | Kết quả |
|---|---|
| **Kích thước tile lúc suy luận** (E05, E08–E10): Restormer tile 384/64 so với full-frame | **+0.723 dB** trên 1111 ảnh (E09: 33.641 dB; CI 95% [+0.670, +0.776], tốt hơn ở 94.9% ảnh). Chủ yếu do cửa sổ nhỏ hơn; NAFNet và MPRNet cũng được lợi +0.52 / +0.54 dB. Đây là cải thiện lúc suy luận, không phải model tốt hơn paper |
| **Ablation có train** (Restormer nhỏ 3.8 M, 20k iter, 112 ảnh test; E11–E14) | Noise floor giữa 2 seed: **0.152 dB** (27.322 / 27.474). **GDFN → FFN thường: −0.330 dB** (vượt noise; −18% tham số). **Thêm loss FFT: +0.002 dB** và **bỏ depthwise conv của MDTA: −0.091 dB**: không phân biệt được với noise |

## 2. Tài liệu

| File | Nội dung |
|---|---|
| [`report/report.md`](report/report.md) (+ `report/report.pdf` nếu đã dựng) | **Báo cáo đầy đủ** (tiếng Việt): bài toán, kiến trúc, baseline, thiết lập, kết quả, ablation, phân tích, giới hạn |
| [`report/slides.md`](report/slides.md) | Slide trình bày (định dạng Marp, 20 slide, có ghi chú người nói). Render: `npx @marp-team/marp-cli report/slides.md --pdf` (cần mạng lần đầu) hoặc extension Marp trong VS Code |
| [`report/qa_prep.md`](report/qa_prep.md) | Chuẩn bị trả lời câu hỏi |
| [`docs/README.md`](docs/README.md) | Mục lục `docs/00`–`docs/13` (nhật ký từng bước, lệnh copy-paste được, kết quả) và [`docs/PLAN.md`](docs/PLAN.md) (kế hoạch + trạng thái từng experiment) |
| `runs/<EXP_ID>/notes.md` | Mục đích và nhận xét từng experiment |

## 3. Cấu trúc thư mục

```
.
├── README.md                # (file này)
├── instruction.txt          # đề bài + tiêu chí chấm
├── report/                  # báo cáo, slide, Q&A
├── docs/                    # hướng dẫn từng bước + kết quả (00-12), PLAN.md
├── scripts/                 # script tự viết: run.sh (logging), eval, baseline, train_ext, p3_*, p4_*, summarize_*
├── ext/                     # phần mở rộng cắm vào basicsr (loss FFT, FFN thường, MDTA không dwconv); KHÔNG sửa Restormer/
├── configs/                 # YAML config tự tạo (smoke test E02, E11-E14)
├── runs/                    # mỗi experiment một thư mục, mỗi lần chạy một attempt (command, env, stdout.log, metrics.json, per_image.csv)
├── results/                 # bảng/hình tổng hợp (P1-P4_*.csv|md, figures/), experiments.csv (1 dòng/attempt)
├── patches/                 # thay đổi tương thích so với Restormer upstream (+ commit upstream)
├── baselines/README.md      # URL + commit + SHA-256 của MPRNet, NAFNet (mã của họ không vào git)
├── Restormer/               # repo gốc swz30/Restormer (không vào git, không sửa; xem patches/)
├── image-deblurring/        # repo tham khảo của người khác (chỉ đọc, không vào git)
└── logs/                    # log thô cài đặt/tải dữ liệu (không vào git)
```

Không vào git (xem `.gitignore`): `Restormer/`, `image-deblurring/`, `baselines/*` (trừ README), `logs/`, `*.pth`, `*.png` (trừ `results/*.png` và `results/figures/*.png`). Vì vậy **dữ liệu, checkpoint và ảnh output phải được tải/tạo lại** theo mục 4.

## 4. Cài đặt

Chi tiết và lý do từng bước: [`docs/01_setup_env.md`](docs/01_setup_env.md).

### 4.1. Môi trường (conda, PyTorch 2.5.1 + CUDA 12.4)

Repo gốc dùng PyTorch 1.8 + CUDA 10.2 nên không chạy được trên GPU đời mới; nhóm dùng PyTorch 2.5.1.

```bash
git clone -b btl https://github.com/tungp55/Restormer-BTLCV.git BTL && cd BTL
conda create -y -n restormer python=3.10 && conda activate restormer
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
pip install matplotlib scikit-learn scikit-image opencv-python yacs joblib natsort h5py tqdm \
            einops gdown addict future lmdb "numpy<2" pyyaml requests scipy tensorboard yapf lpips
pip install fvcore ptflops        # chỉ để đối chiếu FLOPs (số chính thức dùng torch.utils.flop_counter)
```

### 4.2. Repo Restormer (đúng commit) + patch tương thích

Patch gồm 4 file (3 script `generate_patches_*.py` đổi `np.int` thành `int` vì NumPy ≥ 1.24 đã bỏ `np.int`; 1 file `basicsr/version.py` sinh tự động). Commit upstream: `patches/restormer_upstream_commit.txt`.

```bash
git clone https://github.com/swz30/Restormer
cd Restormer && git checkout $(cat ../patches/restormer_upstream_commit.txt) && git apply ../patches/restormer_local_changes.patch && cd ..
# thay "python setup.py develop" (lỗi với setuptools mới) bằng .pth: thêm Restormer/ vào sys.path của env
SP=$(python -c "import site; print(site.getsitepackages()[0])")
echo "$PWD/Restormer" > $SP/restormer_basicsr.pth
python -c "from basicsr.models.archs.restormer_arch import Restormer; print('ok')"
```

Không `pip install basicsr` từ PyPI: bản trong repo Restormer đã được tác giả sửa.

### 4.3. Dữ liệu GoPro

Chi tiết: [`docs/02_download_data.md`](docs/02_download_data.md), [`docs/03_prepare_gopro.md`](docs/03_prepare_gopro.md).

```bash
cd Restormer/Motion_Deblurring
mkdir -p Datasets/Downloads
curl -L -C - --retry 5 -o Datasets/Downloads/GOPRO_Large.zip \
  "https://huggingface.co/datasets/snah/GOPRO_Large/resolve/main/GOPRO_Large.zip"        # ~9.5 GB
cd Datasets/Downloads && unzip -q GOPRO_Large.zip && cd ../..
python ../../scripts/organize_gopro.py --src Datasets/Downloads          # train 2103 cặp, test 1111 cặp
rm -rf Datasets/Downloads/train Datasets/Downloads/test
python generate_patches_gopro.py                                         # 16 824 patch 512x512 (~11 GB) + val crops 256
python ../../scripts/make_subset.py --src Datasets/train/GoPro --dst Datasets/train/GoPro_sub2k  --n 2000   # chỉ cho E02
python ../../scripts/make_subset.py --src Datasets/val/GoPro   --dst Datasets/val/GoPro_sub100   --n 100    # cho E02, E11-E14
cd ../..
```

Tập con **112 ảnh** (mỗi ảnh thứ 10 của test) dùng cho phần lớn so sánh biến thể đã có sẵn trong git: `runs/E05_gopro_tile_sweep/subset_files.txt`.

### 4.4. Checkpoint

Chi tiết và SHA-256: [`docs/06_checkpoints.md`](docs/06_checkpoints.md), [`baselines/README.md`](baselines/README.md).

- **Restormer motion deblurring**: tải bằng trình duyệt từ https://drive.google.com/file/d/1pwcOhDS5Erzk8yfAbu7pXTud606SB4-L/view và lưu thành `Restormer/Motion_Deblurring/pretrained_models/motion_deblurring.pth` (Google Drive hay vượt quota với `gdown`).
- 12 checkpoint còn lại (denoising, defocus, deraining) từ mirror Hugging Face `deepinv/Restormer` (lệnh `curl` trong `docs/06`); kiểm tra load: `python scripts/verify_checkpoints.py`.
- **Denoising (P5):** dữ liệu test CBSD68 / Kodak24 / McMaster / Urban100 (mirror, có SHA-256) và baseline DRUNet (`cszn/DPIR` @ `15bca3fc` + `drunet_color.pth` từ KAIR release): lệnh trong [`docs/13`](docs/13_denoising.md) mục 13.1–13.2 và [`baselines/README.md`](baselines/README.md).
- **Baseline MPRNet / NAFNet** (clone đúng commit + tải checkpoint bằng `gdown` + kiểm tra SHA-256): làm theo khối lệnh trong [`baselines/README.md`](baselines/README.md) (MPRNet @ `43feb2a`, NAFNet @ `2b4af71`). Hai repo chỉ dùng để nạp kiến trúc qua `scripts/baseline_models.py`, không cài thêm gói nào của chúng.

## 5. Chạy lại các experiment E01–E18

Quy ước: kích hoạt env (`conda activate restormer`), đứng ở gốc repo, và **chạy GPU tuần tự từng job một** (GPU 8 GB, RAM 14 GB; kiểm tra `free -h` trước). Mọi lệnh đi qua `scripts/run.sh`, nên mỗi lần chạy tạo `runs/<EXP_ID>/<attempt>/` và một dòng trong `results/experiments.csv`.

```bash
SUB=$PWD/runs/E05_gopro_tile_sweep/subset_files.txt          # tập con 112 ảnh
```

| ID | Nội dung | Lệnh (một dòng) | Tài liệu | Kết quả |
|---|---|---|---|---|
| E01 | Benchmark tốc độ/VRAM | `scripts/run.sh -C Restormer E01_benchmark_speed_vram -- bash -c 'python ../scripts/benchmark_restormer.py --iters 10; python ../scripts/benchmark_restormer.py --iters 10 --amp; python ../scripts/benchmark_restormer.py --iters 10 --small'` | [04](docs/04_benchmark.md) | `runs/E01_*/latest/metrics.json` |
| E02 | Smoke train model đầy đủ (3k iter, sub2k) | `scripts/run.sh -C Restormer -c configs/Deblurring_Restormer_smoke_sub2k.yml E02_gopro_train_smoke_sub2k -- python basicsr/train.py -opt ../configs/Deblurring_Restormer_smoke_sub2k.yml --launcher none` | [05](docs/05_train_smoke.md) | `runs/E02_*/latest/metrics.json` |
| E03 | Pretrained, tile 720/64 fp32, 1111 ảnh (mode `full` = `test.py` gốc, OOM) | `scripts/run.sh -C Restormer/Motion_Deblurring E03_gopro_eval_pretrained -- bash ../../scripts/e03_gopro_eval.sh tiled` | [07](docs/07_eval_gopro_pretrained.md) | `runs/E03_*/…/metrics.json` |
| E04 | Pretrained, **full-frame fp16**, 1111 ảnh | `scripts/run.sh -C Restormer/Motion_Deblurring E04_gopro_eval_fullframe_fp16 -- env PRECISION=fp16 bash ../../scripts/e03_gopro_eval.sh fullframe` | [08](docs/08_eval_fullframe_and_tile_sweep.md) | `runs/E04_*/…/metrics.json` |
| E05 | Quét tile 256/384/512/720 + fp16 + full-frame, 112 ảnh (6 attempt) | `scripts/e05_tile_sweep.sh` (hoặc một cấu hình: `scripts/e05_tile_sweep.sh tiled:384:64:fp32`) rồi `python scripts/summarize_e05.py` | [08](docs/08_eval_fullframe_and_tile_sweep.md) | `results/E05_*.{csv,png}` |
| E06 | MPRNet, full-frame fp16, 1111 ảnh | `scripts/run.sh E06_gopro_eval_mprnet -- env MODEL=mprnet PRECISION=fp16 PAPER_PSNR=32.66 PAPER_SSIM=0.959 bash scripts/baseline_gopro_eval.sh` | [09](docs/09_baselines_gopro.md) | `results/P1_baselines_gopro.{csv,md}` |
| E07 | NAFNet-w64 + TLC, full-frame fp16, 1111 ảnh | `scripts/run.sh E07_gopro_eval_nafnet -- env MODEL=nafnet TLC=1 PRECISION=fp16 PAPER_PSNR=33.69 PAPER_SSIM=0.967 bash scripts/baseline_gopro_eval.sh` | [09](docs/09_baselines_gopro.md) | như E06 |
| E07b | Params + GFLOPs @256² của 3 model | `scripts/run.sh E07b_model_complexity -- python scripts/model_complexity.py` | [09](docs/09_baselines_gopro.md) | `runs/E07b_*/latest/metrics.json` |
| E07c | NAFNet không TLC, 112 ảnh | `scripts/run.sh E07c_gopro_eval_nafnet_noTLC_subset112 -- env MODEL=nafnet TLC=0 PRECISION=fp16 PAPER_PSNR=33.69 PAPER_SSIM=0.967 FILE_LIST=$SUB bash scripts/baseline_gopro_eval.sh` | [09](docs/09_baselines_gopro.md) | `results/P1_nafnet_variants_subset112.csv` |
| E07d | NAFNet + TLC ở fp32, 112 ảnh | `scripts/run.sh E07d_gopro_eval_nafnet_fp32_subset112 -- env MODEL=nafnet TLC=1 PRECISION=fp32 PAPER_PSNR=33.69 PAPER_SSIM=0.967 FILE_LIST=$SUB bash scripts/baseline_gopro_eval.sh` | [09](docs/09_baselines_gopro.md) | như E07c |
| E08 | Tile overlap 0 (cửa sổ cuối dịch lùi), 112 ảnh | `EXP=E08_gopro_tile_nooverlap scripts/e05_tile_sweep.sh tiled:256:0:fp32 tiled:384:0:fp32 tiled:512:0:fp32 tiled:720:0:fp32` | [10](docs/10_tile_ablation.md) | `results/P2_*` |
| E08b | Tile rời nhau hoàn toàn (`partial`), 112 ảnh | `EXP=E08b_gopro_tile_disjoint scripts/e05_tile_sweep.sh tiled:256:0:fp32:partial tiled:384:0:fp32:partial tiled:512:0:fp32:partial tiled:720:0:fp32:partial` | [10](docs/10_tile_ablation.md) | `results/P2_*` |
| E09 | Tile 384/64 fp32, 1111 ảnh | `scripts/run.sh -C Restormer/Motion_Deblurring E09_gopro_tile384_full -- env TILE=384 OVERLAP=64 PRECISION=fp32 bash ../../scripts/e03_gopro_eval.sh tiled` | [10](docs/10_tile_ablation.md) | `results/P2_E09_*.csv` |
| E10 | Tile cho NAFNet (không TLC) và MPRNet, 112 ảnh (5 attempt) | `scripts/e10_baselines_tile.sh` | [10](docs/10_tile_ablation.md) | `results/P2_E10_baselines.{csv,png}` |
| E11 | Restormer nhỏ, L1, 20k iter, **2 seed** (100, 200) | `RUNS="E11a E11b" bash scripts/p3_queue.sh` | [11](docs/11_training_ablation.md) | `results/P3_ablation.{csv,md,png}` |
| E12 | + 0.1·FFT loss | `RUNS=E12 bash scripts/p3_queue.sh` | [11](docs/11_training_ablation.md) | như E11 |
| E13 | GDFN → FFN thường | `RUNS=E13 bash scripts/p3_queue.sh` | [11](docs/11_training_ablation.md) | như E11 |
| E14 | MDTA không depthwise conv | `RUNS=E14 bash scripts/p3_queue.sh` | [11](docs/11_training_ablation.md) | như E11 |
| E11c | Cùng 5 checkpoint, tile 384/64 fp32 | `bash scripts/p3_tile_eval.sh` | [11](docs/11_training_ablation.md) | `results/P3_tile384_supplement.{csv,md}` |
| E16 | Restormer blind, Gaussian màu σ 15/25/50, 4 bộ test | `scripts/run.sh -s 0 E16_gaussian_color_restormer_blind -- env MODEL=restormer_blind OOM_FALLBACK=fp16 bash scripts/p5_denoise_eval.sh` | [13](docs/13_denoising.md) | `results/P5_denoising.{csv,md}` |
| E16b–E18b | Restormer non-blind, fp16, kiểm tra script gốc; DRUNet (chính thức / cả ảnh); Kodak crop 500 | `bash scripts/p5_queue.sh` rồi `python scripts/summarize_p5.py` và `python scripts/p5_qualitative.py` | [13](docs/13_denoising.md) | `results/P5_*` |

Ghi chú:

- **Cả 5 run train của P3 một lệnh** (~7.5 giờ, chạy nền, chịu được crash/reboot: chạy lại lệnh thì run đã xong bị bỏ qua, run dở resume từ checkpoint mới nhất): `nohup setsid bash scripts/p3_queue.sh > logs/p3_queue.log 2>&1 &`. Mỗi run = `scripts/run.sh -C Restormer -c configs/<cfg>.yml -s <seed> <EXP_ID> -- bash ../scripts/p3_train_eval.sh ../configs/<cfg>.yml` (train → đường cong loss → đánh giá 112 ảnh → params/GFLOPs). `p3_queue.sh` không cần `conda activate` (dùng `conda run -n restormer`). Smoke test 400 iter trước khi chạy dài: `docs/11` mục 11.4 (biến `SMOKE_ITERS`).
- E01 và E02 được chạy trước khi có `run.sh` và được chuyển vào cấu trúc `runs/` thủ công (`"migrated": true` trong `meta.json`); lệnh ở bảng là bản tương đương qua `run.sh`.
- Ảnh output đánh giá nằm ngoài git: `Restormer/Motion_Deblurring/results/<EXP_ID>/<attempt>/GoPro/` (Restormer) và `baselines/results/<EXP_ID>/<attempt>/GoPro/` (baseline).
- Chạy lại một experiment tạo **attempt mới**, không ghi đè attempt cũ. Chỉ attempt `valid=yes` trong `results/experiments.csv` được dùng trong báo cáo.

### Dựng PDF báo cáo (không cần pandoc/LaTeX)

```bash
python scripts/md_to_pdf.py report/report.md report/report.pdf   # python-markdown + Chrome headless; xem docstring của script
```

### Dựng lại bảng, hình và phân tích (không cần GPU, chỉ đọc `runs/` và PNG output)

```bash
python scripts/summarize_p1.py        # bảng baseline + kiểm định ghép cặp   -> results/P1_*
python scripts/summarize_p2.py        # tile: E08/E08b/E09/E10                -> results/P2_*
python scripts/summarize_p3.py        # ablation train + noise floor + hình    -> results/P3_*
python scripts/p4_common.py           # kiểm tra 25 run dùng cho phân tích
python scripts/p4_qualitative.py      # 5 hình định tính                       -> results/figures/P4_qual_*.png
python scripts/p4_tile_failure.py     # 57 ảnh tile thua full-frame (~6-8 phút)
python scripts/p4_spectrum.py --all1111   # phổ tần số (~14 phút; bỏ --all1111 nếu chỉ cần 112 ảnh)
python scripts/p4_complexity.py       # accuracy-complexity
python scripts/paired_psnr.py runs/E04_gopro_eval_fullframe_fp16/latest/per_image.csv runs/E06_gopro_eval_mprnet/latest/per_image.csv   # so sánh ghép cặp bất kỳ hai run
```

Các script `p4_*` và `summarize_*` đọc ảnh output đã lưu (`Restormer/Motion_Deblurring/results/…`, `baselines/results/…`) nên cần chạy xong các experiment tương ứng trước.

## 6. Quy ước log

Chi tiết: [`docs/00_logging.md`](docs/00_logging.md). Mỗi lần chạy `scripts/run.sh [-C workdir] [-c config.yml] [-n "ghi chú"] [-s seed] [-r attempt_cũ] <EXP_ID> -- <lệnh>` tạo:

```
runs/<EXP_ID>/<YYYY-mm-dd_HH-MM-SS>/
  command.sh   # thư mục làm việc + lệnh chính xác
  config.yml   # snapshot config (nếu có -c)
  env.txt      # ngày, host, GPU, driver, torch, git hash, pip freeze
  meta.json    # start, end, duration_s, status, exit_code, seed, resume_from, note
  stdout.log   # mỗi dòng có timestamp
  metrics.json, per_image.csv   # do lệnh tự ghi (PSNR/SSIM tổng và từng ảnh, tốc độ, VRAM, ...)
runs/<EXP_ID>/notes.md          # mục đích + nhận xét viết tay
results/experiments.csv         # một dòng/attempt: exp_id, attempt, start, end, duration_s, status, valid, seed, metrics, note, run_dir
```

Hiện có **46 attempt, 39 hợp lệ (`valid=yes`)**: 7 attempt `valid=no` là một lần OOM của E03 (full-frame fp32, giữ làm bằng chứng) và 6 smoke test của P3 (E11a). Không bao giờ ghi đè attempt cũ.

## 7. Phần cứng và thời gian chạy

| | |
|---|---|
| GPU | NVIDIA RTX 4060 Laptop, 8 GB VRAM (driver 580.178.04) |
| CPU / RAM | Intel Core i7-14650HX / 14 GB |
| Phần mềm | Ubuntu, Python 3.10.20, PyTorch 2.5.1 + CUDA 12.4 |
| Tổng thời gian (attempt hợp lệ, `run.sh`) | ≈ 15.3 giờ: P0 2.9 h, P1 1.4 h, P2 3.0 h, P3 8.1 h (phân tích P4 chạy CPU, vài phút mỗi script) |

Thời gian từng loại (GPU dùng chung, chỉ để ước lượng): đánh giá 1111 ảnh full-frame fp16 Restormer ≈ 41 phút (suy luận 26 + đánh giá 14); MPRNet ≈ 50 phút; NAFNet ≈ 27 phút; tile 384/64 fp32 trên 1111 ảnh ≈ 1 h 41; đánh giá 112 ảnh mỗi cấu hình 2–11 phút; train Restormer nhỏ 20k iter: 0.21–0.29 s/iter, **1 h 10 đến 1 h 40 mỗi run** (E11, E12, E13, E14; E11 chạy 2 seed). Model đầy đủ (26.1 M) chỉ vừa batch 2×128 ở fp32 trên 8 GB, nên **không train lại được** đầy đủ (ước tính hàng tháng); mọi số của model đầy đủ là checkpoint công bố.

## 8. Phần mở rộng không sửa Restormer

`Restormer/` không bị sửa ngoài `patches/`. Mã mới (loss FFT, FFN thường, MDTA không dwconv) nằm trong `ext/`; `scripts/train_ext.py` gọi `ext.register()` (đăng ký tên mới vào các factory theo YAML của basicsr) rồi chạy `basicsr.train` nguyên vẹn. Mỗi config P3 chỉ khác `configs/E11_small_L1.yml` đúng một dòng (`diff` thật trong [`docs/11`](docs/11_training_ablation.md)).

## 9. Giới hạn

- Không train được model đầy đủ (không có progressive learning); model nhỏ trong ablation chỉ train 20k iter (~1/70 số mẫu của paper) và chỉ có 2 seed cho baseline, 1 seed cho E12–E14, nên chỉ so được tương đối.
- Phần lớn so sánh biến thể chạy trên tập con 112 ảnh (PSNR thấp hơn ~0.1 dB so với 1111 ảnh); không bao giờ trộn hai tập trong cùng một so sánh.
- GPU laptop dùng chung: thời gian chạy chỉ là ước lượng. Cơ chế giải thích hiện tượng tile mới là **giả thuyết**.
- Denoising chỉ đánh giá checkpoint công bố: nhiễu Gaussian màu σ 15/25/50, một lần lấy mẫu nhiễu, một baseline (DRUNet); không train, không nhiễu thật.
- Danh sách đầy đủ: báo cáo, mục 10.

## 10. Việc còn lại

- Slide Marp chưa được render và kiểm tra bố cục (Marp không có sẵn offline khi viết); nên mở thử bằng VS Code (extension Marp) trước khi trình bày.

## 11. Nguồn và giấy phép

Restormer (swz30/Restormer, MIT), MPRNet (swz30/MPRNet), NAFNet (megvii-research/NAFNet), DPIR/DRUNet (cszn/DPIR) là mã của tác giả gốc, không nằm trong repo này (chỉ ghi URL, commit và SHA-256). Dữ liệu GoPro: Nah et al., CVPR 2017; CBSD68, Kodak24, McMaster, Urban100 (xem `docs/13`). Tài liệu tham khảo đầy đủ: cuối `report/report.md`.
