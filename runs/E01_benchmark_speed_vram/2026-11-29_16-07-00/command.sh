#!/usr/bin/env bash
# E01_benchmark_speed_vram / 2026-11-29_16-07-00 (migrated, run before run.sh existed)
cd /home/tungp/DiHoc/CV/BTL/Restormer
python ../scripts/benchmark_restormer.py --iters 10
python ../scripts/benchmark_restormer.py --iters 10 --amp
python ../scripts/benchmark_restormer.py --iters 10 --small
