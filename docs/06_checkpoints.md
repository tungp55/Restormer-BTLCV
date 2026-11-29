# 06. Tải và kiểm tra checkpoint pretrained

Link Google Drive của tác giả bị vượt quota (xem [02](02_download_data.md)), nên dùng mirror Hugging Face
`deepinv/Restormer`: 12 file `.pth` (~105 MB mỗi file, tổng ~1,25 GB) cho denoising, defocus deblurring và deraining.
Tên file trên mirror **trùng đúng** với tên mà các script test của repo đọc, nên không cần đổi tên.

## 6.1. Script test đọc checkpoint ở đâu

Mặc định `--weights` trỏ vào `./pretrained_models/...` (đường dẫn tương đối, chạy script từ thư mục task):

| Script | Đường dẫn / tên file đọc | YAML (`Options/`) |
|---|---|---|
| `Deraining/test.py` | `pretrained_models/deraining.pth` | `Deraining_Restormer.yml` |
| `Defocus_Deblurring/test_single_image_defocus_deblur.py` | `pretrained_models/single_image_defocus_deblurring.pth` | `DefocusDeblur_Single_8bit_Restormer.yml` |
| `Defocus_Deblurring/test_dual_pixel_defocus_deblur.py` | `pretrained_models/dual_pixel_defocus_deblurring.pth` | `DefocusDeblur_DualPixel_16bit_Restormer.yml` |
| `Denoising/test_real_denoising_{sidd,dnd}.py` | `pretrained_models/real_denoising.pth` | `RealDenoising_Restormer.yml` |
| `Denoising/test_gaussian_color_denoising.py` | `pretrained_models/gaussian_color_denoising` + `_blind.pth` hoặc `_sigma{15,25,50}.pth` | `GaussianColorDenoising_Restormer[Sigma15/25/50].yml` |
| `Denoising/test_gaussian_gray_denoising.py` | `pretrained_models/gaussian_gray_denoising` + `_blind.pth` hoặc `_sigma{15,25,50}.pth` | `GaussianGrayDenoising_Restormer[Sigma15/25/50].yml` |

Tất cả đều `torch.load(weights)` rồi `model.load_state_dict(checkpoint['params'])` (strict mặc định).

## 6.2. Lệnh tải

```bash
cd ~/DiHoc/CV/BTL/Restormer
mkdir -p Denoising/pretrained_models Defocus_Deblurring/pretrained_models Deraining/pretrained_models
BASE=https://huggingface.co/deepinv/Restormer/resolve/main
dl() { curl -L -C - --retry 5 -sS -o "$1/pretrained_models/$2" "$BASE/$2" && echo "done $1/$2"; }

dl Deraining deraining.pth
for f in dual_pixel_defocus_deblurring single_image_defocus_deblurring; do dl Defocus_Deblurring $f.pth; done
for t in color gray; do for v in blind sigma15 sigma25 sigma50; do dl Denoising gaussian_${t}_denoising_$v.pth; done; done
dl Denoising real_denoising.pth
```

Danh sách file trên mirror: `curl -s https://huggingface.co/api/models/deepinv/Restormer/tree/main`
(`-C -` cho phép tải tiếp nếu đứt; **không** chạy hai vòng tải song song vào cùng một file, vì `-C -` sẽ nối tiếp
vào file đang được ghi và làm hỏng file).

SHA-256 của cả 12 file khớp với hash LFS mà Hugging Face API trả về.

## 6.3. Kiểm tra load

Script `scripts/verify_checkpoints.py` (log: `logs/verify_checkpoints.log`) với mỗi checkpoint:
`torch.load(path, map_location='cpu')` → kiểm tra có khoá `params` → dựng `Restormer(**network_g)` từ đúng YAML của task →
`load_state_dict(ckpt['params'], strict=True)` → đếm tham số.

```bash
cd ~/DiHoc/CV/BTL
conda run --no-capture-output -n restormer python scripts/verify_checkpoints.py
```

Tham số khác nhau giữa các task: denoising dùng `LayerNorm_type='BiasFree'`; gray dùng `inp_channels=out_channels=1`;
dual-pixel dùng `inp_channels=6`, `dual_pixel_task=True`; còn lại `WithBias`, 3 kênh.

| Checkpoint | Đường dẫn (trong `Restormer/`) | Kích thước | Khoá | Param | Load strict |
|---|---|---|---|---|---|
| deraining | `Deraining/pretrained_models/deraining.pth` | 104 700 429 | `params` | 26,13M | OK |
| single_image_defocus_deblurring | `Defocus_Deblurring/pretrained_models/single_image_defocus_deblurring.pth` | 104 700 429 | `params` | 26,13M | OK |
| dual_pixel_defocus_deblurring | `Defocus_Deblurring/pretrained_models/dual_pixel_defocus_deblurring.pth` | 104 724 374 | `params` | 26,13M | OK |
| real_denoising | `Denoising/pretrained_models/real_denoising.pth` | 104 611 957 | `params` | 26,11M | OK |
| gaussian_color_denoising_blind | `Denoising/pretrained_models/gaussian_color_denoising_blind.pth` | 104 611 957 | `params` | 26,11M | OK |
| gaussian_color_denoising_sigma15 | `Denoising/pretrained_models/gaussian_color_denoising_sigma15.pth` | 104 611 957 | `params` | 26,11M | OK |
| gaussian_color_denoising_sigma25 | `Denoising/pretrained_models/gaussian_color_denoising_sigma25.pth` | 104 611 957 | `params` | 26,11M | OK |
| gaussian_color_denoising_sigma50 | `Denoising/pretrained_models/gaussian_color_denoising_sigma50.pth` | 104 611 957 | `params` | 26,11M | OK |
| gaussian_gray_denoising_blind | `Denoising/pretrained_models/gaussian_gray_denoising_blind.pth` | 104 601 589 | `params` | 26,11M | OK |
| gaussian_gray_denoising_sigma15 | `Denoising/pretrained_models/gaussian_gray_denoising_sigma15.pth` | 104 601 589 | `params` | 26,11M | OK |
| gaussian_gray_denoising_sigma25 | `Denoising/pretrained_models/gaussian_gray_denoising_sigma25.pth` | 104 601 589 | `params` | 26,11M | OK |
| gaussian_gray_denoising_sigma50 | `Denoising/pretrained_models/gaussian_gray_denoising_sigma50.pth` | 104 601 589 | `params` | 26,11M | OK |
| motion_deblurring (tải tay, xem 6.4) | `Motion_Deblurring/pretrained_models/motion_deblurring.pth` | 104 700 429 | `params` | 26,13M | OK |

Cả 13 file chỉ chứa đúng một khoá `params`; không có `optimizer` hay `iter` (đây là weight đã xuất để suy luận, không resume train được).
Khi chạy test với PyTorch 2.5 có `FutureWarning` của `torch.load` (`weights_only`), chỉ là cảnh báo, không ảnh hưởng.

## 6.4. Motion deblurring (tải bằng trình duyệt)

`motion_deblurring.pth` **không có** trên mirror `deepinv/Restormer`, phải tải tay từ Google Drive:

https://drive.google.com/file/d/1pwcOhDS5Erzk8yfAbu7pXTud606SB4-L/view

→ lưu vào `Restormer/Motion_Deblurring/pretrained_models/motion_deblurring.pth`
(đây là đường dẫn `Motion_Deblurring/test.py` đọc theo mặc định).

Trạng thái trên máy này: file đã được tải bằng trình duyệt và đặt đúng chỗ, load `strict=True` với
`Motion_Deblurring/Options/Deblurring_Restormer.yml` OK (26,13M param).
Thư mục `Motion_Deblurring/pretrained_models/pretrained_models/` (rỗng, có sẵn từ trước) là thừa, không ảnh hưởng.
