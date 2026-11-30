#!/usr/bin/env bash
# E08_gopro_tile_nooverlap / 2026-11-30_11-03-36
cd /home/tungp/DiHoc/CV/BTL/Restormer/Motion_Deblurring
env TILE=720 OVERLAP=0 PRECISION=fp32 LAST_WINDOW=shift FILE_LIST=/home/tungp/DiHoc/CV/BTL/runs/E05_gopro_tile_sweep/subset_files.txt bash ../../scripts/e03_gopro_eval.sh tiled 
