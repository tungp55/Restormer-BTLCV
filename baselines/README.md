# Baselines (third-party code, NOT modified)

The two repos below are cloned here only to **load the architectures** (`scripts/baseline_models.py`).
They are not tracked by git (`.gitignore`); this file records how to rebuild them.
Nothing inside the cloned repos is edited. Output images of the baseline evaluations go to
`baselines/results/<EXP_ID>/<attempt>/GoPro/` (also ignored).

| Dir | Upstream | Commit | Pretrained GoPro checkpoint |
|---|---|---|---|
| `MPRNet/` | https://github.com/swz30/MPRNet | `43feb2aed45f5e0b9082c78c8c455160e30a3a82` | `Deblurring/pretrained_models/model_deblurring.pth` (80 517 630 B) |
| `NAFNet/` | https://github.com/megvii-research/NAFNet | `2b4af71ebe098a92a75910c233a3965a3e93ede4` | `experiments/pretrained_models/NAFNet-GoPro-width64.pth` (271 778 961 B) |

```bash
cd ~/DiHoc/CV/BTL/baselines
git clone https://github.com/swz30/MPRNet            && git -C MPRNet checkout 43feb2aed45f5e0b9082c78c8c455160e30a3a82
git clone https://github.com/megvii-research/NAFNet  && git -C NAFNet checkout 2b4af71ebe098a92a75910c233a3965a3e93ede4
mkdir -p MPRNet/Deblurring/pretrained_models NAFNet/experiments/pretrained_models
# both checkpoints are on the authors' Google Drive (links from their READMEs); gdown works without a browser:
gdown "https://drive.google.com/uc?id=1QwQUVbk6YVOJViCsOKYNykCsdJSVGRtb" -O MPRNet/Deblurring/pretrained_models/model_deblurring.pth
gdown "https://drive.google.com/uc?id=1S0PVRbyTakYY9a82kujgZLbMihfNBLfC" -O NAFNet/experiments/pretrained_models/NAFNet-GoPro-width64.pth
sha256sum MPRNet/Deblurring/pretrained_models/model_deblurring.pth NAFNet/experiments/pretrained_models/NAFNet-GoPro-width64.pth
```

Expected SHA-256 (of the files we downloaded and used):

```
70a45be8899bc168bea8dae14be56f90b2343d7f674ee8c52d53ac51d6cb144b  MPRNet/.../model_deblurring.pth
329d3ab4077b8d6b7ff61de376e483714667960bf85be027bf4335cda701196f  NAFNet/.../NAFNet-GoPro-width64.pth
```

Sources of the links: MPRNet `README.md` ("Quick Run", Deblurring), NAFNet `readme.md` / `docs/GoPro.md` (NAFNet-GoPro-width64).
