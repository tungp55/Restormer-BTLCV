#!/usr/bin/env bash
# E06_gopro_eval_mprnet / 2026-11-30_08-12-16
cd /home/tungp/DiHoc/CV/BTL
env MODEL=mprnet PRECISION=fp16 PAPER_PSNR=32.66 PAPER_SSIM=0.959 bash scripts/baseline_gopro_eval.sh 
