# 02. Tải dữ liệu và checkpoint

Link Google Drive trong `download_data.py` của repo hay bị lỗi
**"Too many users have viewed or downloaded this file recently"** (vượt quota) khi tải bằng `gdown`.
Giải pháp: dùng mirror Hugging Face, hoặc tải bằng trình duyệt.

## 2.1. GoPro (motion deblurring)

Bản chính thức của tác giả dataset (Seungjun Nah) trên Hugging Face, `GOPRO_Large.zip` ≈ 9,5 GB:

```bash
cd ~/DiHoc/CV/BTL/Restormer/Motion_Deblurring
mkdir -p Datasets/Downloads
curl -L -C - --retry 5 -o Datasets/Downloads/GOPRO_Large.zip \
  "https://huggingface.co/datasets/snah/GOPRO_Large/resolve/main/GOPRO_Large.zip"
```

(`-C -` cho phép tải tiếp nếu bị đứt giữa chừng.)

Cấu trúc gốc: `GOPRO_Large/{train,test}/GOPRxxxx_xx_xx/{blur,blur_gamma,sharp}/*.png`
(2103 cặp train, 1111 cặp test). Restormer dùng `blur` (không phải `blur_gamma`) làm input, `sharp` làm target.

## 2.2. Checkpoint pretrained (tải bằng trình duyệt)

- Motion deblurring: https://drive.google.com/file/d/1pwcOhDS5Erzk8yfAbu7pXTud606SB4-L/view
  (thư mục: https://drive.google.com/drive/folders/1czMyfRTQDX3j3ErByYeZ1PM4GVLbJeGK)
  → lưu vào `Restormer/Motion_Deblurring/pretrained_models/motion_deblurring.pth`
- Các task khác (denoising, defocus, deraining) có mirror trên Hugging Face, tải được bằng `curl`:
  https://huggingface.co/deepinv/Restormer/tree/main
