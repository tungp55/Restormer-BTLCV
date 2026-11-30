#!/usr/bin/env bash
# E10_baselines_tile_subset112 / 2026-11-30_11-54-26
cd /home/tungp/DiHoc/CV/BTL
env MODEL=mprnet TLC=0 PRECISION=fp16 TILE=720 OVERLAP=64 FILE_LIST=/home/tungp/DiHoc/CV/BTL/runs/E05_gopro_tile_sweep/subset_files.txt PAPER_PSNR=32.66 PAPER_SSIM=0.959 bash scripts/baseline_gopro_eval.sh 
