#!/usr/bin/env bash
# E18b_kodak500crop_drunet / 2026-12-01_08-56-35
cd /home/tungp/DiHoc/CV/BTL
env MODEL=drunet DATASETS=Kodak500_ffdnet_crop bash scripts/p5_denoise_eval.sh 
