# 03. Chuẩn bị dữ liệu GoPro

Tất cả lệnh chạy trong `Restormer/Motion_Deblurring`, env `restormer`.

## 3.1. Giải nén và sắp xếp lại

`GOPRO_Large.zip` có cấu trúc theo từng sequence, còn Restormer cần cấu trúc phẳng `input/` + `target/`.

```bash
cd ~/DiHoc/CV/BTL/Restormer/Motion_Deblurring/Datasets/Downloads
unzip -q GOPRO_Large.zip                   # -> train/, test/
cd ../..
python ../../scripts/organize_gopro.py --src Datasets/Downloads
#   train: 2103 pairs -> Datasets/Downloads/GoPro
#   test : 1111 pairs -> Datasets/test/GoPro
rm -rf Datasets/Downloads/train Datasets/Downloads/test   # chỉ còn lại blur_gamma, không dùng
```

Tên file mới: `GOPRxxxx_xx_xx-000001.png` (thêm tên sequence vì các sequence trùng tên frame).

## 3.2. Cắt patch (script gốc của repo)

```bash
python generate_patches_gopro.py
```

- Train: patch 512×512, overlap 256 → **16 824 patch** (~11 GB) trong `Datasets/train/GoPro/{input,target}_crops`
- Val: center crop 256×256 của 1111 ảnh test → `Datasets/val/GoPro/{input,target}_crops`
- Chạy ~vài phút với 10 process.

## 3.3. Tạo subset (để thử nghiệm nhanh)

Dùng symlink nên không tốn thêm dung lượng:

```bash
python ../../scripts/make_subset.py --src Datasets/train/GoPro --dst Datasets/train/GoPro_sub2k --n 2000
python ../../scripts/make_subset.py --src Datasets/val/GoPro   --dst Datasets/val/GoPro_sub100 --n 100
```

## Cấu trúc cuối cùng

```
Motion_Deblurring/Datasets/
├── Downloads/GOPRO_Large.zip, GoPro/{input,target}   # 2103 ảnh full 1280x720
├── test/GoPro/{input,target}                         # 1111 ảnh test full-res
├── train/GoPro/{input,target}_crops                  # 16824 patch 512
├── train/GoPro_sub2k/...                             # 2000 patch (symlink)
├── val/GoPro/{input,target}_crops                    # 1111 crop 256
└── val/GoPro_sub100/...                              # 100 crop (symlink)
```
