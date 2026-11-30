# 01. Cài đặt môi trường

Máy: RTX 4060 Laptop 8 GB, driver hỗ trợ CUDA 13.0, Ubuntu, miniconda.

Repo gốc dùng PyTorch 1.8 + CUDA 10.2, **không chạy trên GPU RTX 40xx** (kiến trúc Ada, sm_89).
Vì vậy dùng PyTorch 2.5.1 + CUDA 12.4 (wheel tự kèm CUDA runtime, không cần cài `nvcc`).

## 1.1. Clone repo

```bash
cd ~/DiHoc/CV/BTL
git clone https://github.com/swz30/Restormer
# (tham khảo) repo cải tiến của sinh viên khác, chỉ để đọc:
git clone https://github.com/hamzafer/image-deblurring.git
```

## 1.2. Tạo env conda

```bash
conda create -y -n restormer python=3.10
conda activate restormer

pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124

pip install matplotlib scikit-learn scikit-image opencv-python yacs joblib natsort h5py tqdm \
            einops gdown addict future lmdb "numpy<2" pyyaml requests scipy tensorboard yapf lpips
```

Khác với `INSTALL.md` của repo:
- `tb-nightly` → `tensorboard` (bản ổn định).
- `numpy<2` để tránh lỗi các API cũ đã bị xoá.

## 1.3. Cài basicsr (bản nằm trong repo Restormer)

Lệnh gốc `python setup.py develop --no_cuda_ext` **bị lỗi** với setuptools mới
(`ModuleNotFoundError: No module named 'torch'`, do setuptools gọi `pip install -e` trong môi trường build cô lập).
Thay bằng cách thêm thư mục repo vào `sys.path` của env (tương đương `develop`, không build CUDA extension,
mà Restormer cũng không cần):

```bash
SP=$(python -c "import site; print(site.getsitepackages()[0])")
echo ~/DiHoc/CV/BTL/Restormer > $SP/restormer_basicsr.pth
```

> Không `pip install basicsr` từ PyPI: bản trong repo Restormer đã bị sửa (thêm `ImageCleanModel`,
> `Dataset_PairedImage` với progressive learning, ...).

## 1.4. Sửa code cho tương thích

`np.int` đã bị xoá trong NumPy ≥ 1.24:

```bash
sed -i 's/dtype=np\.int)/dtype=int)/' Motion_Deblurring/generate_patches_gopro.py Denoising/generate_patches_*.py
```

`train.sh` gọi `torch.distributed.launch` với 8 GPU. Với 1 GPU **không dùng `train.sh`**, gọi thẳng:

```bash
python basicsr/train.py -opt <file.yml> --launcher none
```

## 1.5. Kiểm tra

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name())"
python -c "from basicsr.models.archs.restormer_arch import Restormer; print('ok')"
```

## 1.6. Thư viện thêm cho baseline (P1)

```bash
pip install fvcore ptflops          # chỉ để đối chiếu cách đếm FLOPs (fvcore 0.1.5.post20221221, ptflops 0.7.5)
```

- Số FLOPs chính thức của báo cáo lấy từ `scripts/model_complexity.py` (`torch.utils.flop_counter.FlopCounterMode`, không cần gói ngoài);
  `fvcore` cho kết quả khớp (Restormer 154.88, MPRNet 760.0, NAFNet 63.09 GFLOPs ở 256×256; xem [09](09_baselines_gopro.md)). `ptflops` chỉ được thử một lần.
- **Không chạy ptflops / đếm FLOPs trên CPU với Restormer ở 256×256:** tiến trình dùng > 4,6 GB RAM, trên máy 14 GB đang mở VSCode thì kernel kill (OOM) tiến trình. Mọi phép đếm FLOPs chạy trên GPU.
- MPRNet và NAFNet được clone vào `baselines/` (không sửa code; URL, commit, nguồn checkpoint, SHA-256: `baselines/README.md`). Cả hai chỉ dùng để nạp kiến trúc qua `scripts/baseline_models.py`,
  nên **không cài thêm** gói nào của hai repo (không `pip install` NAFNet/basicsr của NAFNet, vì trùng tên với `basicsr` của Restormer).

