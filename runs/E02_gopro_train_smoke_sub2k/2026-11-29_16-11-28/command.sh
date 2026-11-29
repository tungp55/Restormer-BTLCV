#!/usr/bin/env bash
# E02_gopro_train_smoke_sub2k / 2026-11-29_16-11-28 (migrated, run before run.sh existed)
cd /home/tungp/DiHoc/CV/BTL/Restormer
python basicsr/train.py -opt ../configs/Deblurring_Restormer_smoke_sub2k.yml --launcher none
