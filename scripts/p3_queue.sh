#!/usr/bin/env bash
# P3 queue: run the five training runs (E11 x2 seeds, E12, E13, E14) ONE AFTER ANOTHER on the single GPU.
# Each run is its own attempt through scripts/run.sh (logged, appended to results/experiments.csv).
#
#   nohup setsid bash scripts/p3_queue.sh > logs/p3_queue.log 2>&1 &         # env `restormer` NOT needed: conda run is used inside
#   RUNS="E12 E13" bash scripts/p3_queue.sh                                   # only some runs
#
# Safe to start again after a crash / reboot: runs that already have a status=ok attempt (same EXP_ID and seed) are skipped,
# and an unfinished run resumes from its newest checkpoint (basicsr auto-resume; the new attempt notes `-r <previous attempt>`).
# Memory guard (host: 14 GB RAM, 8 GB GPU, OOM-killed once before): waits until >= 4 GB RAM is available, gives up after 30 min.
set -uo pipefail
BTL="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$BTL"
R="conda run --no-capture-output -n restormer"

# key | EXP_ID | config | seed | note
ALL=(
  "E11a|E11_gopro_small_L1|E11_small_L1|100|E11 baseline, seed 100: small Restormer, L1, 20k iters, patch 128 x batch 8"
  "E11b|E11_gopro_small_L1|E11_small_L1_seed200|200|E11 baseline, seed 200 (noise floor)"
  "E12|E12_gopro_small_L1_fft|E12_small_L1_fft|100|E12: L1 + 0.1 * FFT loss (rfft2 real/imag), seed 100"
  "E13|E13_gopro_small_plainffn|E13_small_plainFFN|100|E13: GDFN -> plain FFN (conv1x1-GELU-conv1x1), seed 100"
  "E14|E14_gopro_small_nodwattn|E14_small_noDWattn|100|E14: MDTA without depthwise 3x3 on Q/K/V, seed 100"
)
WANT="${RUNS:-E11a E11b E12 E13 E14}"

attempts() {  # attempts <exp_id> <seed> <status>  -> attempt folder names, oldest first
  python3 - "$@" <<'PY'
import csv, sys
exp, seed, status = sys.argv[1:4]
for r in csv.DictReader(open('results/experiments.csv')):
    if r['exp_id'] == exp and r['seed'] == seed and r['status'] == status:
        print(r['attempt'])
PY
}

for entry in "${ALL[@]}"; do
  IFS='|' read -r key exp cfg seed note <<< "$entry"
  [[ " $WANT " == *" $key "* ]] || continue
  if [[ -n "$(attempts "$exp" "$seed" ok)" ]]; then echo "[$(date '+%F %T')] skip $key: an ok attempt exists"; continue; fi
  for i in $(seq 1 30); do   # memory guard
    avail=$(awk '/MemAvailable/ {printf "%d", $2/1024}' /proc/meminfo)
    [[ $avail -ge 4000 ]] && break
    echo "[$(date '+%F %T')] only ${avail} MiB RAM available, waiting 60 s ($i/30)"; sleep 60
  done
  [[ $avail -ge 4000 ]] || { echo "[$(date '+%F %T')] not enough RAM, stop"; exit 1; }
  prev="$(attempts "$exp" "$seed" failed; attempts "$exp" "$seed" interrupted)"; prev="$(echo "$prev" | sort | tail -1)"
  rflag=(); [[ -n "$prev" ]] && rflag=(-r "$prev") && note="$note (resumed after $prev)"
  echo "[$(date '+%F %T')] === $key: $exp ($cfg, seed $seed)"; free -h | sed -n 2p; nvidia-smi --query-gpu=memory.used --format=csv,noheader
  $R scripts/run.sh -C Restormer -c "configs/$cfg.yml" -s "$seed" "${rflag[@]}" -n "$note" "$exp" -- \
      bash ../scripts/p3_train_eval.sh "../configs/$cfg.yml"
  code=$?
  echo "[$(date '+%F %T')] === $key finished with exit code $code"
  sleep 5
done
echo "[$(date '+%F %T')] queue done"
