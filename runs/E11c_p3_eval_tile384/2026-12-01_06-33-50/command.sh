#!/usr/bin/env bash
# E11c_p3_eval_tile384 / 2026-12-01_06-33-50
cd /home/tungp/DiHoc/CV/BTL/Restormer/Motion_Deblurring
env WEIGHTS=/home/tungp/DiHoc/CV/BTL/Restormer/experiments/E14_small_noDWattn/models/net_g_latest.pth NET_CONFIG=/home/tungp/DiHoc/CV/BTL/configs/E14_small_noDWattn.yml FILE_LIST=/home/tungp/DiHoc/CV/BTL/runs/E05_gopro_tile_sweep/subset_files.txt TILE=384 OVERLAP=64 PRECISION=fp32 bash ../../scripts/e03_gopro_eval.sh tiled 
