# 11. Thí nghiệm có train: ablation với Restormer nhỏ (P3: E11, E12, E13, E14)

P0-P2 chỉ **đánh giá checkpoint có sẵn**. P3 là phần đầu tiên **tự train**. Model đầy đủ (26,1 M tham số) không train được trên GPU 8 GB ngoài batch 2×128 ([04](04_benchmark.md), [05](05_train_smoke.md)),
nên ta train **Restormer nhỏ** (3,8 M tham số) và chỉ hỏi câu hỏi *tương đối*: đổi **đúng một yếu tố** thì PSNR thay đổi bao nhiêu, so với dao động ngẫu nhiên giữa các lần train (seed)?

| Experiment | Thay đổi so với E11 (đúng một yếu tố) | Giả thuyết |
|---|---|---|
| `E11_gopro_small_L1` | (mốc) Restormer nhỏ, loss L1, **2 seed** (100, 200) | Độ dao động giữa hai seed là *noise floor*: mọi chênh lệch phải so với nó |
| `E12_gopro_small_L1_fft` | loss: L1 → **L1 + 0.1 · FFT** (phần thực và ảo của `rfft2`) | Blur làm mất tần số cao, L1 thiên về tần số thấp → loss tần số giúp khôi phục cạnh |
| `E13_gopro_small_plainffn` | GDFN → **FFN thường** (conv1x1 → GELU → conv1x1, cùng độ rộng, không gating, không depthwise conv) | GDFN đóng góp (Restormer paper, Bảng 7) |
| `E14_gopro_small_nodwattn` | MDTA **bỏ depthwise conv 3×3 trên Q/K/V** (giữ attention theo kênh) | Phần "cục bộ" của MDTA đóng góp |

Quy ước log/attempt: [00](00_logging.md). Ghi chú chi tiết: `runs/E11_*/notes.md` … `runs/E14_*/notes.md`; smoke test: `runs/E11a_p3_smoke_test/notes.md`.
Code mới nằm trong `BTL/ext/` và `BTL/scripts/` (**không sửa gì trong `Restormer/` hay `baselines/`**). Kết quả: `results/P3_ablation.{csv,md,png}`, `results/P3_paired_tests.csv`.

## 11.1. Thiết lập chung (giống nhau ở cả 5 run)

| | Paper (Restormer đầy đủ) | P3 (mọi run) |
|---|---|---|
| Kiến trúc | dim 48, blocks [4,6,6,8], refinement 4 (26,1 M) | **dim 24, blocks [2,3,3,4], refinement 2** (3,813 M; 21,65 GFLOPs @256², E01 ước 3,8 M) |
| Dữ liệu train | GoPro, 16 824 patch (**512×512**, overlap 256, cắt từ ảnh train bằng `generate_patches_gopro.py`; xem [03](03_prepare_gopro.md)) | **toàn bộ 16 824 patch**, crop ngẫu nhiên 128×128 + lật/xoay |
| Patch / batch | progressive 128→384, batch 8→1 mỗi GPU × 8 GPU | **cố định 128, batch 8**, 1 GPU (không progressive: không vừa 8 GB) |
| Số iter | 300 000 | **20 000** (≈ 9,5 epoch; 160 k mẫu, so với ~11 triệu mẫu của lịch progressive của paper: 92k·64 + 64k·40 + 48k·32 + 36k·16 + 36k·8 + 24k·8, gấp ~70 lần) |
| Optimizer | AdamW, lr 3e-4, weight decay 1e-4, β = (0.9, 0.999) | giống paper |
| Lịch lr | 92k iter lr 3e-4 rồi cosine → 1e-6 trong 208k iter (30,7% / 69,3%) | **6 000 iter 3e-4, rồi cosine → 1e-6 trong 14 000 iter** (cùng tỷ lệ 30/70) |
| Gradient clip | `clip_grad_norm_(…, 0.01)` (có trong repo) | giống (giữ nguyên) |
| Loss | L1 | L1 (E12: L1 + 0.1 · FFT) |
| Validation | mỗi 4k iter, 1111 crop 256 | mỗi 2k iter trên **100 crop** (`GoPro_sub100`), chỉ để theo dõi; **không chọn checkpoint**: luôn lấy iter 20 000 |
| Checkpoint | mỗi 4k | mỗi 2k (`net_g_<iter>.pth`, `training_states/<iter>.state`) |
| Dataloader | 8 worker/GPU | **4 worker** (máy 14 GB RAM) |
| Seed | | `manual_seed` 100 cho mọi run; E11 thêm seed 200 |

Tốc độ (smoke test, có dataloader): E11 0,287 s/iter ⇒ 20k iter ≈ 1 h 36 min; E12 0,290 (1 h 37); E13 0,206 (1 h 09); E14 0,262 (1 h 27). Chọn **20k iter** của kế hoạch, **cùng một số iter cho mọi run**.

**Đánh giá (cùng giao thức E04/E05):** checkpoint iter 20 000 → **full-frame, fp16 autocast, 112 ảnh** (tập con E05: mỗi ảnh thứ 10 của GoPro test, `runs/E05_gopro_tile_sweep/subset_files.txt`) → PNG → `scripts/eval_psnr_ssim.py`
(PSNR MATLAB trên uint8 RGB, SSIM (b) = `basicsr` 3D). Params và GFLOPs (1 MAC = 1 FLOP, đầu vào 256×256) từ `scripts/model_complexity.py`. Pretrained Restormer đầy đủ trên cùng tập con và cùng giao thức: 32.828 dB (E05/E04), để thấy khoảng cách
giữa model nhỏ 20k iter và model paper.

Không có "full-frame fp32" riêng: model nhỏ cũng chạy được fp32 nhưng giữ fp16 cho đúng giao thức E04/E05 (E07d: fp16 ≈ fp32 tới 0.0003 dB với NAFNet).

## 11.2. Code mở rộng trong `BTL/ext/` (đọc phần này để trình bày)

Nguyên tắc: **không sửa và không copy-paste Restormer**. basicsr tạo mọi thứ **theo tên** trong YAML, nên chỉ cần "đăng ký" tên mới:

```
YAML                         basicsr (Restormer/basicsr/…)                              ext/
network_g.type: X      →     models/archs/__init__.py: define_network() duyệt         ←  archs.py: RestormerPlainFFN, RestormerNoDWAttn
                             danh sách `_arch_modules`, lấy getattr(module, X)
pixel_opt.type: Y      →     models/image_restoration_model.py:                        ←  losses.py: L1FFTLoss
                             getattr(basicsr.models.losses, Y)(**pixel_opt)
```

`ext.register()` (file `ext/__init__.py`) chỉ làm hai việc: (1) thêm module `ext.archs` vào `basicsr.models.archs._arch_modules`; (2) gán `L1FFTLoss` làm thuộc tính của `basicsr.models.losses`. Sau đó vòng train của basicsr chạy **nguyên vẹn**.

| File | Nội dung |
|---|---|
| `ext/__init__.py` | `register()` (idempotent) và `build_network(opt)` (dựng network từ dict `network_g`, dùng cho đánh giá/FLOPs) |
| `ext/losses.py` | `fft_l1()` và `L1FFTLoss` (E12) |
| `ext/blocks.py` | `PlainFFN` (E13) |
| `ext/archs.py` | `RestormerPlainFFN` (E13), `RestormerNoDWAttn` (E14): lớp con của `Restormer` |
| `scripts/train_ext.py` | Gọi `ext.register()` rồi `basicsr.train.main()`; cùng dòng lệnh với `basicsr/train.py` (~10 dòng) |

### E12: `L1FFTLoss` (`ext/losses.py`)

```python
l1 = F.l1_loss(pred, target)
fp, ft = torch.fft.rfft2(pred.float()), torch.fft.rfft2(target.float())      # N×C×H×(W/2+1), số phức
lf = F.l1_loss(torch.view_as_real(fp), torch.view_as_real(ft))             # |Re| và |Im| trung bình
loss = loss_weight * (l1 + 0.1 * lf)
```

- **Tài liệu làm theo:** "frequency reconstruction loss" của **MIMO-UNet** (Cho et al., *Rethinking Coarse-to-Fine Approach in Single Image Deblurring*, ICCV 2021): L1 giữa FFT 2-D của dự đoán và GT, phần thực và ảo, trọng số λ = 0.1; sau đó DeepRFT (Mao et al., AAAI 2023)
  dùng lại dạng `L1 + 0.1·FFT`. **MPRNet và NAFNet không có FFT loss** (đã grep trong `baselines/`: không có "fft"; MPRNet dùng thêm *edge loss*). Khác MIMO-UNet: một tỷ lệ (Restormer chỉ có một output), và `rfft2` một phía thay cho `torch.rfft(onesided=False)`.
- **Chuẩn hoá FFT:** dùng `norm='backward'` mặc định của torch (không chia), **đúng như MIMO-UNet/DeepRFT**. Hệ quả cần biết: một bin FFT có độ lớn cỡ √(H·W) = 128 lần sai số điểm ảnh, nên số hạng FFT **lớn hơn nhiều** số hạng L1 dù λ = 0.1. Loss ghi vào log mỗi 100 iter
  (`[L1FFTLoss] … weighted fft/l1 = …`): trong smoke test tỷ số `0.1·FFT / L1` ≈ 4.6-6.7 và trong run 20k iter 3.1-8.4 (trung vị 5.8), tức gradient bị **số hạng tần số chi phối**, không phải "L1 cộng một chút FFT". (Cấu hình `fft_norm='ortho'` sẽ cho tỷ số ~0.1; **chưa chạy**, xem 11.7.)
- Với loss này `l_pix` trong log là **L1 + 0.1·FFT** (không so sánh được trực tiếp với `l_pix` của E11); hình `P3_ablation.png` vẽ riêng số hạng L1 (cột `l1` trong `loss_curve.csv`).

### E13: `PlainFFN` (`ext/blocks.py`, `ext/archs.py`)

```
GDFN (FeedForward gốc):  x → conv1x1(dim→2h) → depthwise conv3x3(2h) → chia đôi (x1, x2) → GELU(x1)·x2 → conv1x1(h→dim)       h = int(dim·2.66)
PlainFFN (E13):          x → conv1x1(dim→h) → GELU → conv1x1(h→dim)                                                           cùng h
```

Cùng độ rộng ẩn `h` và cùng `ffn_expansion_factor`, nên phần bị bỏ chính xác là **(1) gating** (nhánh x2 và phép nhân) và **(2) depthwise conv 3×3** (thành phần duy nhất trộn không gian trong FFN). Số tham số mỗi khối: 2·dim·h thay vì 3·dim·h + 18·h.
Đây là ablation "FN so với GDFN" của Restormer (Bảng 7), nhưng ở đây bỏ cả hai thành phần cùng lúc (paper tách riêng GFN và DFN), và FFN nhỏ đi ~1/3 nên **tham số giảm 18,1%** (xem 11.5): chênh PSNR có thể do capacity chứ không chỉ do thiết kế block.

Cách "cắm" không copy code: `RestormerPlainFFN.__init__` gọi `super().__init__()` để dựng **Restormer thường**, rồi với mỗi `TransformerBlock` thay `blk.ffn = PlainFFN(dim, ffn_expansion_factor, bias)`. Vì Restormer thường được dựng trước,
với cùng seed **mọi tham số còn lại có đúng giá trị khởi tạo như E11** (chỉ phần FFN khác) và forward/U-Net/LayerNorm/skip được thừa kế nguyên vẹn.

### E14: `RestormerNoDWAttn` (`ext/archs.py`)

MDTA gốc (`Attention` trong `restormer_arch.py`): `qkv = DWConv3×3(Conv1×1(x))` → tách q, k, v → `softmax(normalize(q)·normalize(k)ᵀ · temperature) · v` (ma trận attention **C×C**, "transposed") → `Conv1×1`.
**Cái bị bỏ:** chỉ `Attention.qkv_dwconv` (depthwise 3×3 trên 3·dim kênh), thay bằng `nn.Identity()` (forward gốc gọi `self.qkv_dwconv(...)` nên cứ thế đi qua).
**Cái giữ:** attention theo kênh toàn cục, `temperature` học được, nhiều head, `Conv1×1` vào và ra. **Hệ quả:** q, k, v là hàm theo từng pixel của đầu vào (mất ngữ cảnh 3×3 cục bộ), attention map vẫn gom thông tin toàn ảnh.
Bỏ 27·dim tham số mỗi khối (tổng 50 544 trên 3,813 M: −1,3%). Đây đúng là phép bỏ "MDTA → MTA" trong Bảng 7 của paper. Cùng lý do như E13 (dựng Restormer thường rồi thay), phần còn lại giữ nguyên khởi tạo của E11 (các trọng số dwconv vẫn được khởi tạo rồi bị bỏ nên không làm lệch chuỗi số ngẫu nhiên).

### Các script quanh `ext/`

| Script | Việc làm |
|---|---|
| `scripts/train_ext.py` | Gọi `ext.register()` + `basicsr.train.main()`. Train tự **resume**: nếu `Restormer/experiments/<name>/training_states/*.state` đã có, `basicsr.train` nạp file mới nhất (trọng số, optimizer, scheduler, iter); chỉ cần chạy lại đúng lệnh |
| `scripts/p3_train_eval.sh` | Một attempt = train → `p3_loss_curve.py` → đánh giá full-frame fp16 112 ảnh (qua `e03_gopro_eval.sh fullframe`) → `model_complexity.py` → gộp vào `metrics.json` |
| `scripts/p3_loss_curve.py` | Đọc `train_*.log` của basicsr → `loss_curve.csv` (iter, lr, loss, val PSNR, thêm `l1`, `fft_over_l1` cho E12), `train_summary.json` (it/s, loss cuối, số lần resume), sao log gốc vào `train_logs/` |
| `scripts/p3_smoke_config.py` | Rút gọn một YAML thành smoke test (N iter, tên `smoke_<name>`) |
| `scripts/p3_queue.sh` | Chạy tuần tự 5 run, kiểm tra RAM trước mỗi run, bỏ qua run đã `ok`, resume run dở |
| `scripts/summarize_p3.py` | Bảng, kiểm định ghép cặp, noise floor, hình |
| `scripts/test_motion_deblur_tiled.py` | Thêm `--config` (đọc `network_g` từ YAML; type lạ dựng qua `ext`); mặc định **không đổi** |
| `scripts/e03_gopro_eval.sh` | Thêm biến `WEIGHTS`, `NET_CONFIG`; mặc định không đổi |
| `scripts/model_complexity.py` | Thêm `--config`; mặc định không đổi |

## 11.3. Config: mỗi experiment một YAML, khác E11 đúng một chỗ

`configs/E11_small_L1.yml` (seed 100) là gốc (chú thích đầy đủ trong file). Các biến thể sinh bằng `sed` đổi đúng dòng cần thiết (đây là `diff` thật):

```
$ diff configs/E11_small_L1.yml configs/E11_small_L1_seed200.yml      # E11 seed thứ hai
6c6:   name: E11_small_L1_seed100  →  name: E11_small_L1_seed200
10c10: manual_seed: 100            →  manual_seed: 200

$ diff configs/E11_small_L1.yml configs/E12_small_L1_fft.yml            # E12: chỉ đổi loss
6c6:   name: E11_small_L1_seed100  →  name: E12_small_L1_fft
94c94: type: L1Loss                →  type: L1FFTLoss
96c96: reduction: mean             →  fft_weight: 0.1

$ diff configs/E11_small_L1.yml configs/E13_small_plainFFN.yml          # E13: chỉ đổi network_g.type
6c6:   name: …                     →  name: E13_small_plainFFN
50c50: type: Restormer             →  type: RestormerPlainFFN

$ diff configs/E11_small_L1.yml configs/E14_small_noDWattn.yml          # E14
6c6:   name: …                     →  name: E14_small_noDWattn
50c50: type: Restormer             →  type: RestormerNoDWAttn
```

(`name` quyết định thư mục `Restormer/experiments/<name>/` và `tb_logger/<name>/`; ngoài ra mọi thứ, gồm dữ liệu, thứ tự iter, lịch lr, `manual_seed: 100`, giống hệt.)
E12, E13, E14 dùng **seed 100 = seed của E11 lần đầu**, nên cùng thứ tự dữ liệu và (E12) cùng khởi tạo với E11-seed100: so sánh E12 với E11-seed100 là *ghép cặp theo seed*. Vẫn không bỏ được dao động do cuDNN không tất định
(`cudnn.benchmark = True` trong `train.py`); chính E11 seed 100 vs 200 đo tổng dao động.

## 11.4. Lệnh chạy

```bash
cd ~/DiHoc/CV/BTL
free -h                              # máy 14 GB RAM, GPU 8 GB: kiểm tra trước, một job GPU một lúc
R="conda run --no-capture-output -n restormer"

# smoke test (400 iter, 4 ảnh đánh giá) cho từng cấu hình, rồi thử resume bằng cách kill sau checkpoint iter 300
$R scripts/run.sh -C Restormer -c configs/E12_small_L1_fft.yml -s 100 -n "smoke ..." E11a_p3_smoke_test -- \
    env SMOKE_ITERS=400 bash ../scripts/p3_train_eval.sh ../configs/E12_small_L1_fft.yml

# 5 run chính, tuần tự (~7,5 giờ); chạy nền, chịu được crash/reboot (chạy lại lệnh này để tiếp tục)
nohup setsid bash scripts/p3_queue.sh > logs/p3_queue.log 2>&1 &
#   mỗi run = scripts/run.sh -C Restormer -c configs/<cfg>.yml -s <seed> <EXP_ID> -- bash ../scripts/p3_train_eval.sh ../configs/<cfg>.yml

bash scripts/p3_tile_eval.sh          # (bổ sung, E11c) đánh giá lại 5 checkpoint bằng tile 384/64 fp32, ~20 phút
$R python scripts/summarize_p3.py    # bảng, kiểm định, hình
```

Checkpoint và tensorboard: `Restormer/experiments/<name>/` (`models/net_g_<iter>.pth`, `net_g_latest.pth`), `Restormer/tb_logger/<name>/`. Ảnh output đánh giá: `Restormer/Motion_Deblurring/results/<EXP_ID>/<attempt>/GoPro/`. Không vào git.

## 11.5. Smoke test (E11a)

Trước các run 2 giờ, mỗi cấu hình được chạy 400 iter qua đúng pipeline thật (`runs/E11a_p3_smoke_test/`, mọi attempt `valid=no` vì không phải kết quả): cả 4 cấu hình train, validate, lưu checkpoint, đánh giá full-frame và đo params/GFLOPs bình thường.
Ngoài ra thử **resume**: chạy 600 iter, `pkill` sau checkpoint iter 300, chạy lại đúng lệnh cũ → log `Resuming training from epoch: 0, iter: 300`, lr liên tục, hoàn tất bình thường (`n_resumes = 1`).

| Cấu hình | s/iter | Params (M) | GFLOPs @256² |
|---|---|---|---|
| E11 baseline | 0.287 | 3.813 | 21.65 |
| E12 + FFT loss | 0.290 | 3.813 | 21.65 |
| E13 FFN thường | 0.206 | 3.121 (−18,1%) | 17.13 (−20,9%) |
| E14 MDTA không dwconv | 0.262 | 3.763 (−1,3%) | 21.01 (−3,0%) |

## 11.6. Kết quả chính (full-frame fp16, 112 ảnh, iter 20 000)

Mốc tham chiếu trên cùng 112 ảnh: ảnh mờ gốc **25.488 dB** (SSIM(b) 0.8583); Restormer đầy đủ pretrained full-frame fp16 **32.828 dB** (0.9602) (E05). Số liệu: `results/P3_ablation.{csv,md}`; mỗi run: `runs/E1x_*/notes.md`.

| Run (attempt) | PSNR (dB) | SSIM (b) | Params (M) | GFLOPs @256² | Δ vs trung bình E11 (dB) | Δ vs E11 seed 100, ghép cặp theo ảnh [CI 95%] | Δ / seed spread | Trên noise floor? | Train |
|---|---|---|---|---|---|---|---|---|---|
| **E11 seed 100** (`2026-11-30_22-33-17`) | 27.322 | 0.8951 | 3.813 | 21.65 | −0.076 | (mốc) | | | 1 h 39 |
| **E11 seed 200** (`2026-12-01_00-14-56`) | 27.474 | 0.8971 | 3.813 | 21.65 | +0.076 | +0.152 [+0.114, +0.189] (97/112 ảnh) | | | 1 h 38 |
| **E12** L1 + 0.1·FFT | 27.401 | 0.8955 | 3.813 | 21.65 | **+0.002** | +0.078 [+0.033, +0.123] (67/112) | 0.01 | **không** | 1 h 38 |
| **E13** GDFN → FFN thường | 27.068 | 0.8890 | **3.121 (−18,1%)** | **17.13 (−20,9%)** | **−0.330** | −0.254 [−0.307, −0.201] (18/112) | **2.2** | **có** | 1 h 10 |
| **E14** MDTA không dwconv | 27.307 | 0.8943 | 3.763 (−1,3%) | 21.01 (−3,0%) | **−0.091** | −0.015 [−0.046, +0.016] (53/112) | 0.6 | **không** | 1 h 28 |

![P3: loss huấn luyện, PSNR validation, và tác động của từng thay đổi so với noise floor](../results/P3_ablation.png)

**Noise floor (E11, hai seed).** Hai seed cách nhau **0.152 dB** (27.322 vs 27.474; SSIM 0.0020; validation 28.964 vs 29.218 = 0.254 dB). Với n = 2: s = 0.152 / √2 = **0.107 dB** (chỉ **1 bậc tự do**: đây là số thô, khoảng tin cậy của σ rất rộng, không dùng để "chứng minh" gì).
Sai số 1σ của hiệu "một run đơn − trung bình hai seed" là s·√1.5 = 0.131 dB, nên quy ước "**trên noise floor**" ở đây là |Δ| > 2·0.131 = **0.263 dB** (và đồng thời so với seed spread: cột "Δ / seed spread"). Ngưỡng này là *khiêm tốn* cho n = 2; một seed thứ ba sẽ làm nó đáng tin hơn (chưa chạy: ngoài kế hoạch, xem 11.9).
Hình bên phải: dải xanh = khoảng giữa hai seed E11, thanh sai số = ±1σ.

**Điều quan trọng khi đọc CI ghép cặp theo ảnh.** CI 95% ở cột 7 chỉ mô tả dao động *giữa các ảnh test* của một cặp run, **không** có dao động giữa các lần train. Seed không phải nhiễu theo từng ảnh mà là khác biệt có hệ thống của cả model: seed 200 tốt hơn seed 100 ở **97/112 ảnh (86,6%)**, p = 1e-12.
Hệ quả cụ thể: E12 "có ý nghĩa" khi so với seed 100 (+0.078, CI không chứa 0) nhưng cũng "có ý nghĩa" theo chiều ngược lại khi so với seed 200 (−0.074 [−0.118, −0.029]); E12 nằm **giữa** hai seed (27.322 < 27.401 < 27.474). Một thí nghiệm chỉ có một seed và chỉ báo CI theo ảnh sẽ kết luận sai. Vì vậy kết luận dựa trên noise floor ở trên.
(`results/P3_paired_tests.csv` có đủ cả hai phép so.) Với E12-E14, so sánh với E11 seed 100 là *ghép cặp theo seed* (cùng thứ tự dữ liệu, E12 cùng khởi tạo; E14 mọi trọng số giữ lại có khởi tạo đúng bằng E11, E13 186/230 tensor; kiểm tra bằng script, không log), nhưng cuDNN không tất định nên vẫn có dao động.

## 11.7. Từng giả thuyết

| | Giả thuyết | Kết luận | Bằng chứng |
|---|---|---|---|
| **E12** | Loss tần số (FFT) giúp khôi phục cạnh | **Không được ủng hộ** (không phân biệt với noise) | Δ = +0.002 dB so với trung bình E11 (= 0.01 × seed spread); nằm giữa hai seed. Cùng kết luận ở validation (29.12, giữa 28.96 và 29.22) và ở tile 384 (+0.033). Số hạng L1 cuối train bằng E11 (0.0225 vs 0.0222), nên loss không đổi chất lượng L1 mà cũng không giúp PSNR |
| **E13** | GDFN đóng góp (so với FFN thường) | **Được ủng hộ**, kèm lưu ý capacity | −0.330 dB (2.2 × spread, > 0.263), **thấp hơn cả hai seed** E11; validation thấp hơn suốt quá trình train; ở tile 384 −0.483 (2.3 × spread). **Nhưng** FFN thường cũng nhỏ hơn: −18,1% params, −20,9% GFLOPs, nên không tách được "gating/dwconv" khỏi "capacity". Đổi lại train nhanh hơn 29% |
| **E14** | dwconv trong MDTA đóng góp | **Không được ủng hộ** (không phân biệt với noise) | Δ = −0.091 dB so với trung bình (0.6 × spread, < 0.263), −0.015 so với seed 100 (CI [−0.046, +0.016]); ở tile 384 −0.129 (0.6 × spread). Không bác bỏ được một hiệu ứng ≲ 0.2 dB |

**So với paper (Bảng 7 của Restormer).** Theo bản HTML của paper (ar5iv; **tôi chưa đối chiếu với PDF**, nên xem là số tham khảo): ablation của paper là denoising Gaussian màu σ = 50 trên Urban100, model ~25 M, 100k iter, patch 128, và cho thấy bỏ dwconv khỏi MDTA ("MTA" so với MDTA, cùng FN) giảm khoảng 0.15 dB; đổi GDFN thành FN thường (cùng MTA) giảm khoảng 0.26 dB
(đồng thời FLOPs/params cũng khác một chút). Hướng giống nhau: ở E13 ta thấy −0.33 dB (cùng cỡ), ở E14 −0.09 dB (cùng dấu, cùng cỡ nhưng **chìm trong noise 0.15 dB** nên không khẳng định được). Khác nhau nhiều về nhiệm vụ (deblur vs denoise), quy mô (3,8 M vs 25 M), số iter (20k vs 100k), và tập đánh giá, nên chỉ nên đọc là "không mâu thuẫn".

## 11.8. Đánh giá bổ sung: tile 384/64 (E11c)

Không có trong kế hoạch; chạy lại *đánh giá* (không train lại) cho cả 5 checkpoint với tile 384 / overlap 64 / fp32 (`runs/E11c_p3_eval_tile384/notes.md`, `results/P3_tile384_supplement.{csv,md}`), vì P2 đã chỉ ra cách suy luận đổi PSNR ~0.7 dB và model được train ở patch 128.

| Run | PSNR full-frame fp16 (bảng chính) | PSNR tile 384/64 fp32 | tile − full | Δ vs trung bình E11 (tile) |
|---|---|---|---|---|
| E11 seed 100 | 27.322 | 27.970 | +0.648 | −0.103 |
| E11 seed 200 | 27.474 | 28.177 | +0.703 | +0.103 |
| E12 L1 + FFT | 27.401 | 28.107 | +0.706 | +0.033 |
| E13 FFN thường | 27.068 | 27.591 | +0.522 | **−0.483** |
| E14 MDTA không dwconv | 27.307 | 27.944 | +0.637 | −0.129 |

Seed spread của E11 ở tile = 0.207 dB. **Kết luận không đổi** (E12 và E14 trong noise, E13 dưới cả hai seed, 2.3 × spread). Tile cho **+0.52 đến +0.71 dB** cho cả 5 model: hiện tượng của P2 (suy luận full-frame bất lợi vì thống kê toàn cục theo kênh lệch với lúc train) cũng xuất hiện ở model nhỏ train từ đầu trên patch 128.
Gợi ý phù hợp (không phải bằng chứng): PSNR validation trên 100 crop 256×256 (28.96-29.22 dB) cao hơn PSNR full-frame 112 ảnh (27.32-27.47 dB) nhưng tập ảnh khác nhau (ảnh mờ gốc: 26.35 dB trên crop, 25.49 dB trên full-frame); tính theo gain so với ảnh mờ: crop +2.6 đến +2.9 dB, full-frame +1.84 đến +1.99 dB, tile 384 +2.48 đến +2.69 dB.

## 11.9. Chi phí, giới hạn, điều chưa làm

- **Chi phí/run** (cả attempt = train + đánh giá ~2 phút): E11 1 h 41 / 1 h 40 (0,290 s/iter), E12 1 h 40 (0,290), E14 1 h 31 (0,262), E13 1 h 12 (0,207); tổng 5 run ≈ 7 h 45 (22:33 → 06:18). VRAM khi train E11 ≈ 6,8 GB (nvidia-smi, 8 GB GPU); RAM dùng tối đa ≈ 8 GB (`free -h`, còn ≥ 6,5 GB available).
- **Một seed cho E12-E14** (seed 100) và **hai seed cho E11**: noise floor chỉ có 1 bậc tự do. Delta nhỏ hơn ~0.26 dB (E12, E14) *không phát hiện được* ở thiết lập này; điều này không có nghĩa là hiệu ứng bằng 0. Một seed thứ ba cho E11 (~1 h 40) hoặc seed thứ hai cho E12-E14 sẽ thu hẹp độ bất định; **chưa chạy** (E15 và việc thêm seed ngoài kế hoạch; xin ý kiến).
- **Chưa hội tụ:** 20k iter × batch 8 (≈ 9,5 epoch; ~70 lần ít mẫu hơn paper), PSNR validation còn tăng ~0.16-0.23 dB trong 4k iter cuối (phần lớn do lr giảm theo cosine về 1e-6; mức tăng 2k iter cuối chỉ 0.02-0.07 dB). Tác động của GDFN/MDTA ở ngân sách train này có thể khác ở 300k iter hoặc model đầy đủ.
- **E12:** chỉ một trọng số (0.1) và một chuẩn hoá FFT (`backward`, theo MIMO-UNet/DeepRFT; số hạng FFT chiếm ~5-6 × L1). **Chưa chạy** `norm='ortho'` (loss gần như L1 + chút tần số) và các trọng số khác; kết luận "FFT loss không giúp" chỉ đúng cho đúng cấu hình đã chạy.
- **E13 lẫn capacity:** xem 11.7. **E14** chỉ bỏ dwconv (không bỏ attention hoàn toàn).
- **Validation PSNR** dùng 100 crop của chính GoPro test (monitoring, không chọn checkpoint); 112 ảnh đánh giá cuối trùng nguồn ảnh với các crop đó nhưng checkpoint luôn là iter 20 000 nên không có thiên lệch chọn lọc.
- **Phần không được log qua `run.sh`:** (1) tính lại `loss_curve.csv`/`train_summary.json` của E11 seed 100 bằng parser đã sửa (xem `runs/E11_gopro_small_L1/notes.md`); (2) script kiểm tra khởi tạo giống nhau giữa E11 và E13/E14 (chạy trên CPU, chỉ dựng model, không train/đánh giá); (3) `summarize_p3.py` (CPU) và hình;
  (4) thử nhanh `ext` (dựng model, tính số tham số) trước smoke test; (5) xoá `Restormer/experiments/smoke_*` sau smoke test. Mọi lần train và suy luận GPU tạo số trong bảng đều là attempt `valid=yes` trong `results/experiments.csv`; smoke test (`E11a_*`) được đặt `valid=no`.
- **Sai số được sửa trong lúc làm:** parser log bỏ sót iter ≥ 1000 (xem E11 notes); không ảnh hưởng PSNR/SSIM.

## 11.10. Tóm tắt

Restormer nhỏ (3,8 M) train 20k iter trên GoPro đạt **27.32 / 27.47 dB** (2 seed; ảnh mờ 25.49, Restormer paper 32.83) trên 112 ảnh full-frame; **hai seed cách nhau 0.15 dB** (86,6% ảnh khác biệt có hệ thống), và đó là thước đo cho mọi delta.
**GDFN → FFN thường mất 0.33 dB** (2.2 × noise; −18% params) là hiệu ứng duy nhất vượt noise; **loss FFT** (+0.00 dB) và **bỏ dwconv của MDTA** (−0.09 dB) **không phân biệt được với noise**. Kết luận giữ nguyên khi đánh giá bằng tile 384/64 (E11c), vốn cho +0.5 đến +0.7 dB cho mọi model.

