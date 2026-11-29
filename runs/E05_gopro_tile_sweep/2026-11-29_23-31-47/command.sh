#!/usr/bin/env bash
# E05_gopro_tile_sweep / 2026-11-29_23-31-47
cd /home/tungp/DiHoc/CV/BTL/Restormer/Motion_Deblurring
env TILE=0 OVERLAP=0 PRECISION=fp16 FILE_LIST=/home/tungp/DiHoc/CV/BTL/runs/E05_gopro_tile_sweep/subset_files.txt bash ../../scripts/e03_gopro_eval.sh fullframe 
