#!/usr/bin/env bash
# E07c_gopro_eval_nafnet_noTLC_subset112 / 2026-11-30_09-29-00
cd /home/tungp/DiHoc/CV/BTL
env MODEL=nafnet TLC=0 PRECISION=fp16 PAPER_PSNR=33.69 PAPER_SSIM=0.967 FILE_LIST=/home/tungp/DiHoc/CV/BTL/runs/E05_gopro_tile_sweep/subset_files.txt bash scripts/baseline_gopro_eval.sh 
