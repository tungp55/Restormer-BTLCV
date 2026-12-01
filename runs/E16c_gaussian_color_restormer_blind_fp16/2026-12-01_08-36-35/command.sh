#!/usr/bin/env bash
# E16c_gaussian_color_restormer_blind_fp16 / 2026-12-01_08-36-35
cd /home/tungp/DiHoc/CV/BTL
env MODEL=restormer_blind PRECISION=fp16 bash scripts/p5_denoise_eval.sh 
