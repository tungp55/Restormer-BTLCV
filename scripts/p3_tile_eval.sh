#!/usr/bin/env bash
# Supplementary P3 evaluation (experiment E11c_p3_eval_tile384): the SAME final checkpoints (iter 20000) of E11-E14,
# evaluated with tiled inference (tile 384, overlap 64, fp32; the best setting of E05/E09) on the same 112-image subset.
# Purpose: P2 found that the test protocol (full-frame vs tile) changes PSNR by ~0.7 dB for Restormer; this checks whether the
# P3 deltas (measured full-frame fp16, the main protocol) survive a different inference protocol. No retraining.
#
#   bash scripts/p3_tile_eval.sh                 (env `restormer` NOT needed: conda run is used inside; GPU job, one at a time)
set -uo pipefail
BTL="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$BTL"
R="conda run --no-capture-output -n restormer"
SUBSET="$BTL/runs/E05_gopro_tile_sweep/subset_files.txt"
for cfg in E11_small_L1 E11_small_L1_seed200 E12_small_L1_fft E13_small_plainFFN E14_small_noDWattn; do
  read -r name seed < <(python3 -c "import yaml,sys; c=yaml.safe_load(open(sys.argv[1])); print(c['name'], c['manual_seed'])" "configs/$cfg.yml")
  w="$BTL/Restormer/experiments/$name/models/net_g_latest.pth"
  [[ -f "$w" ]] || { echo "skip $name: no $w"; continue; }
  $R scripts/run.sh -C Restormer/Motion_Deblurring -c "configs/$cfg.yml" -s "$seed" -n "$name, final checkpoint, tile 384 overlap 64 fp32, 112 imgs (supplementary to the full-frame fp16 main eval)" \
      E11c_p3_eval_tile384 -- env WEIGHTS="$w" NET_CONFIG="$BTL/configs/$cfg.yml" FILE_LIST="$SUBSET" TILE=384 OVERLAP=64 PRECISION=fp32 \
      bash ../../scripts/e03_gopro_eval.sh tiled || echo "!! $name failed (kept as valid=no)"
  sleep 2
done
