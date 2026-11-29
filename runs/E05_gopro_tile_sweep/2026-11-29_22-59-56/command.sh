#!/usr/bin/env bash
# E05_gopro_tile_sweep / 2026-11-29_22-59-56
cd /home/tungp/DiHoc/CV/BTL/Restormer/Motion_Deblurring
env TILE=384 OVERLAP=64 PRECISION=fp32 FILE_LIST=/home/tungp/DiHoc/CV/BTL/runs/E05_gopro_tile_sweep/subset_files.txt bash ../../scripts/e03_gopro_eval.sh tiled 
