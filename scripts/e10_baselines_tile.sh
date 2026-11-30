#!/usr/bin/env bash
# E10 driver: tiling for the baselines (MPRNet, NAFNet without TLC) on the 112-image subset of E05.
# Every setting is its own attempt of E10 through scripts/run.sh -> scripts/baseline_gopro_eval.sh (same protocol as E06/E07c:
# fp16 autocast, evaluation from the PNGs). Settings run SEQUENTIALLY (one GPU). Full-frame NAFNet-noTLC is NOT run here:
# E07c is the same protocol (reused by scripts/summarize_p2.py).
#
# Usage (env `restormer` active, any cwd):
#   scripts/e10_baselines_tile.sh                         # the 5 default settings
#   scripts/e10_baselines_tile.sh nafnet:384:64           # only the listed ones: <model>:<tile>:<overlap>   (tile 0 = full frame)
set -uo pipefail
BTL="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$BTL"   # run.sh uses the cwd as working directory; baseline_gopro_eval.sh is given relative to BTL
EXP=E10_baselines_tile_subset112
export FILE_LIST="$BTL/runs/E05_gopro_tile_sweep/subset_files.txt"
[[ -s "$FILE_LIST" ]] || { echo "missing $FILE_LIST" >&2; exit 2; }

SETTINGS=("$@")
[[ ${#SETTINGS[@]} -gt 0 ]] || SETTINGS=(nafnet:384:64 nafnet:720:64 mprnet:0:0 mprnet:384:64 mprnet:720:64)

for s in "${SETTINGS[@]}"; do
  IFS=: read -r model tile overlap <<< "$s"
  case "$model" in nafnet) pp=33.69; ps=0.967 ;; mprnet) pp=32.66; ps=0.959 ;; *) echo "unknown model $model" >&2; exit 2 ;; esac
  if [[ "$tile" == 0 ]]; then proto="full-frame"; overlap=0; else proto="tile $tile / overlap $overlap"; fi
  note="$model WITHOUT TLC (plain model); $proto; fp16 autocast; subset every 10th image ($(wc -l < "$FILE_LIST") imgs)"
  [[ "$model" == mprnet ]] && note="$model; $proto; fp16 autocast; subset every 10th image ($(wc -l < "$FILE_LIST") imgs)"
  "$BTL/scripts/run.sh" -n "$note" "$EXP" -- \
      env MODEL="$model" TLC=0 PRECISION=fp16 TILE="$tile" OVERLAP="$overlap" FILE_LIST="$FILE_LIST" PAPER_PSNR="$pp" PAPER_SSIM="$ps" \
      bash scripts/baseline_gopro_eval.sh || echo "!! attempt for $s failed (kept as valid=no)"
  sleep 2   # attempt folders are named by second
done
