#!/usr/bin/env bash
# P3 driver: train one config with BTL/ext + evaluate the final checkpoint, in ONE attempt (run it through scripts/run.sh).
#
#   scripts/run.sh -C Restormer -c configs/E12_small_L1_fft.yml -s 100 -n "..." E12_gopro_small_L1_fft -- \
#       bash ../scripts/p3_train_eval.sh ../configs/E12_small_L1_fft.yml
#
# Steps
#   1. train      python scripts/train_ext.py -opt <config>          (cwd Restormer/; resumes by itself if experiments/<name>/training_states exists)
#   2. logs       scripts/p3_loss_curve.py -> $RUN_DIR/loss_curve.csv, train_summary.json, train_logs/
#   3. evaluate   full-frame fp16 on the 112-image E05 subset: scripts/e03_gopro_eval.sh fullframe (same protocol as E04/E05) -> metrics.json, per_image.csv
#   4. complexity scripts/model_complexity.py --config <config>  (params, GFLOPs @ 256x256, GPU)
#   merge: train_summary + complexity are added to metrics.json
# Env: SMOKE_ITERS=N   shortened run: schedule cut to N iterations (scripts/p3_smoke_config.py), eval on 4 images only.
#      EVAL_ONLY=1     skip training (use the existing experiments/<name>/models/net_g_latest.pth)
set -euo pipefail
BTL="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${RUN_DIR:?must be run through scripts/run.sh}"
CFG="$(realpath "${1:?usage: p3_train_eval.sh <config.yml>}")"
SUBSET="$BTL/runs/E05_gopro_tile_sweep/subset_files.txt"
export TQDM_MININTERVAL=60

if [[ -n "${SMOKE_ITERS:-}" ]]; then
  python "$BTL/scripts/p3_smoke_config.py" "$CFG" "$RUN_DIR/smoke_config.yml" --iters "$SMOKE_ITERS"
  CFG="$RUN_DIR/smoke_config.yml"
  head -4 "$SUBSET" > "$RUN_DIR/smoke_subset.txt"; SUBSET="$RUN_DIR/smoke_subset.txt"
fi
NAME="$(python -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['name'])" "$CFG")"
EXPDIR="$BTL/Restormer/experiments/$NAME"
echo "== P3 run: config=$CFG name=$NAME  ($(date '+%F %T'))"; free -h | sed -n 1,2p

# ---- 1. training (GPU) ----
if [[ -z "${EVAL_ONLY:-}" ]]; then
  echo "== train"
  (cd "$BTL/Restormer" && python "$BTL/scripts/train_ext.py" -opt "$CFG" --launcher none)
fi
[[ -f "$EXPDIR/models/net_g_latest.pth" ]] || { echo "no final checkpoint in $EXPDIR/models" >&2; exit 3; }

# ---- 2. loss curve / training summary ----
python "$BTL/scripts/p3_loss_curve.py" "$EXPDIR" --out "$RUN_DIR"

# ---- 3. evaluation: full-frame fp16, 112-image subset (the E05 protocol) ----
echo "== evaluation"
(cd "$BTL/Restormer/Motion_Deblurring" && \
  env WEIGHTS="$EXPDIR/models/net_g_latest.pth" NET_CONFIG="$CFG" FILE_LIST="$SUBSET" PRECISION=fp16 \
  bash ../../scripts/e03_gopro_eval.sh fullframe)

# ---- 4. complexity + merge into metrics.json ----
python "$BTL/scripts/model_complexity.py" --config "$CFG" --out "$RUN_DIR/complexity.json"
python - "$RUN_DIR" "$NAME" "$CFG" <<'PY'
import json, os, sys
d, name, cfg = sys.argv[1:4]
m = json.load(open(os.path.join(d, 'metrics.json')))
m.update({'name': name, 'config': os.path.relpath(cfg, os.environ['BTL'])})
for f in ('train_summary.json', 'complexity.json'):
    m.update(json.load(open(os.path.join(d, f))))
json.dump(m, open(os.path.join(d, 'metrics.json'), 'w'), indent=2)
print(json.dumps({k: m[k] for k in ('name', 'psnr', 'ssim_basicsr', 'params_M', 'gflops_256', 'train_iters', 'l_pix_last1000')}, indent=2))
PY
echo "== done. checkpoints: $EXPDIR/models"
