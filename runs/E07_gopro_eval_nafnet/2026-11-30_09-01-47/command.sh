#!/usr/bin/env bash
# E07_gopro_eval_nafnet / 2026-11-30_09-01-47
cd /home/tungp/DiHoc/CV/BTL
env MODEL=nafnet TLC=1 PRECISION=fp16 PAPER_PSNR=33.69 PAPER_SSIM=0.967 bash scripts/baseline_gopro_eval.sh 
