#!/usr/bin/env bash
# E16b_gaussian_color_restormer_nonblind / 2026-12-01_08-04-38
cd /home/tungp/DiHoc/CV/BTL
env MODEL=restormer_sigma OOM_FALLBACK=fp16 bash scripts/p5_denoise_eval.sh 
