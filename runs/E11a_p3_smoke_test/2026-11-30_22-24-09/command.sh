#!/usr/bin/env bash
# E11a_p3_smoke_test / 2026-11-30_22-24-09
cd /home/tungp/DiHoc/CV/BTL/Restormer
env SMOKE_ITERS=400 bash ../scripts/p3_train_eval.sh ../configs/E13_small_plainFFN.yml 
