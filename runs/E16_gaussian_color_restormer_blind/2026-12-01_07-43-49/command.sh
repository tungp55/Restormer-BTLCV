#!/usr/bin/env bash
# E16_gaussian_color_restormer_blind / 2026-12-01_07-43-49
cd /home/tungp/DiHoc/CV/BTL
env MODEL=restormer_blind OOM_FALLBACK=fp16 bash scripts/p5_denoise_eval.sh 
