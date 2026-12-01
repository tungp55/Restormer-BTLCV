#!/usr/bin/env bash
# E18_kodak500crop_restormer_blind / 2026-12-01_08-55-26
cd /home/tungp/DiHoc/CV/BTL
env MODEL=restormer_blind DATASETS=Kodak500_ffdnet_crop bash scripts/p5_denoise_eval.sh 
