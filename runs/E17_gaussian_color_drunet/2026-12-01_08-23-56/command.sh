#!/usr/bin/env bash
# E17_gaussian_color_drunet / 2026-12-01_08-23-56
cd /home/tungp/DiHoc/CV/BTL
env MODEL=drunet DRUNET_MODE=onesplit bash scripts/p5_denoise_eval.sh 
