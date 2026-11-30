#!/usr/bin/env bash
# E08b_gopro_tile_disjoint / 2026-11-30_11-10-45
cd /home/tungp/DiHoc/CV/BTL/Restormer/Motion_Deblurring
env TILE=256 OVERLAP=0 PRECISION=fp32 LAST_WINDOW=partial FILE_LIST=/home/tungp/DiHoc/CV/BTL/runs/E05_gopro_tile_sweep/subset_files.txt bash ../../scripts/e03_gopro_eval.sh tiled 
