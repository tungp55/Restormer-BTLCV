#!/usr/bin/env bash
# E11a_p3_smoke_test / 2026-11-30_22-26-08
cd /home/tungp/DiHoc/CV/BTL/Restormer
env SMOKE_ITERS=400 bash ../scripts/p3_train_eval.sh ../configs/E14_small_noDWattn.yml 
