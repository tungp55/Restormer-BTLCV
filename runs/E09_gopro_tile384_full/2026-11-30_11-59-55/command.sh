#!/usr/bin/env bash
# E09_gopro_tile384_full / 2026-11-30_11-59-55
cd /home/tungp/DiHoc/CV/BTL/Restormer/Motion_Deblurring
env TILE=384 OVERLAP=64 PRECISION=fp32 bash ../../scripts/e03_gopro_eval.sh tiled 
