#!/usr/bin/env bash
# E04_gopro_eval_fullframe_fp16 / 2026-11-29_22-10-03
cd /home/tungp/DiHoc/CV/BTL/Restormer/Motion_Deblurring
env PRECISION=fp16 bash ../../scripts/e03_gopro_eval.sh fullframe 
