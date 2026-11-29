#!/usr/bin/env bash
# E05 driver: tile-size / precision sweep on the every-10th-image subset of the GoPro test set.
# Runs the settings SEQUENTIALLY (shared GPU), each as its own attempt of E05 through scripts/run.sh.
#
# Usage (env `restormer` active, any cwd):
#   scripts/e05_tile_sweep.sh                        # all 6 settings
#   scripts/e05_tile_sweep.sh tiled:512:64:fp32      # only the listed settings  <mode>:<tile>:<overlap>:<precision>
# A failing attempt is kept (run.sh marks it valid=no) and the sweep continues with the next setting.
#
# Subset: runs/E05_gopro_tile_sweep/subset_files.txt  (every 10th image of the natural-sorted test list, indices 0,10,20,...)
#   ls Restormer/Motion_Deblurring/Datasets/test/GoPro/input | sort -V | sed 's/\.png$//' | awk 'NR%10==1' > <that file>
set -uo pipefail
BTL="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXP=E05_gopro_tile_sweep
export FILE_LIST="$BTL/runs/$EXP/subset_files.txt"
[[ -s "$FILE_LIST" ]] || { echo "missing $FILE_LIST" >&2; exit 2; }

SETTINGS=("$@")
[[ ${#SETTINGS[@]} -gt 0 ]] || SETTINGS=(tiled:256:32:fp32 tiled:384:64:fp32 tiled:512:64:fp32 tiled:720:64:fp32 tiled:720:64:fp16 fullframe:0:0:fp16)

for s in "${SETTINGS[@]}"; do
  IFS=: read -r mode tile overlap prec <<< "$s"
  if [[ "$mode" == fullframe ]]; then note="full-frame (no tiling), $prec autocast"; else note="tile $tile, overlap $overlap, $prec"; fi
  note="$note; subset every 10th image ($(wc -l < "$FILE_LIST") imgs)"
  "$BTL/scripts/run.sh" -C "$BTL/Restormer/Motion_Deblurring" -n "$note" "$EXP" -- \
      env TILE="$tile" OVERLAP="$overlap" PRECISION="$prec" FILE_LIST="$FILE_LIST" \
      bash ../../scripts/e03_gopro_eval.sh "$mode" || echo "!! attempt for $s failed (kept as valid=no)"
  sleep 2   # attempt folders are named by second
done
