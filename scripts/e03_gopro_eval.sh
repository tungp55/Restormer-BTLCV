#!/usr/bin/env bash
# E03 driver: inference (Motion_Deblurring/test.py, unchanged) + PSNR/SSIM evaluation, in ONE attempt.
#
# Usage (inside scripts/run.sh, cwd = Restormer/Motion_Deblurring, env `restormer` active):
#   scripts/run.sh -C Restormer/Motion_Deblurring -n "<note>" E03_gopro_eval_pretrained -- \
#       bash ../../scripts/e03_gopro_eval.sh full
#   ... -- bash ../../scripts/e03_gopro_eval.sh tiled        # fallback if the full image OOMs
#       (env TILE=720 OVERLAP=64 override the tiled settings)
#
# Images go to  Restormer/Motion_Deblurring/results/<EXP_ID>/<ATTEMPT>/GoPro/  (one folder per attempt,
# so a failed/partial attempt never mixes with a later one).
# Adds to metrics.json: wall time, per-image time, model-forward time, peak VRAM (torch + nvidia-smi).
set -euo pipefail

MODE="${1:-full}"
BTL="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${RUN_DIR:?must be run through scripts/run.sh}"
EXP_ID="${EXP_ID:-E03_gopro_eval_pretrained}"
ATTEMPT="${ATTEMPT:-$(basename "$RUN_DIR")}"
DATA=./Datasets
RES="./results/$EXP_ID/$ATTEMPT"           # test.py appends /GoPro
PRED="$RES/GoPro"
export TQDM_MININTERVAL=60                 # keep stdout.log readable (tqdm uses \r)

case "$MODE" in
  full)  TEST=(test.py --input_dir "$DATA" --result_dir "$RES" --dataset GoPro); TILED=0; TILE=0; OVERLAP=0 ;;
  tiled) TILE="${TILE:-720}"; OVERLAP="${OVERLAP:-64}"; TILED=1
         TEST=("$BTL/scripts/test_motion_deblur_tiled.py" --input_dir "$DATA" --result_dir "$RES" --dataset GoPro
               --tile "$TILE" --tile_overlap "$OVERLAP") ;;
  *) echo "mode must be full|tiled" >&2; exit 2 ;;
esac

# ---- 1. inference (GPU) with nvidia-smi sampling ----
BASE_MIB=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 250 > "$RUN_DIR/vram_samples.csv" &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null || true' EXIT
echo "== inference ($MODE) -> $PRED | baseline VRAM ${BASE_MIB} MiB"
T0=$(date +%s.%N)
python "$BTL/scripts/gpu_stats_wrapper.py" --out "$RUN_DIR/gpu_stats.json" "${TEST[@]}"
T1=$(date +%s.%N)
kill $SAMPLER 2>/dev/null || true; trap - EXIT; sleep 0.5

python - "$RUN_DIR" "$T0" "$T1" "$BASE_MIB" "$TILED" "$TILE" "$OVERLAP" "$PRED" <<'PY'
import json, os, sys
run_dir, t0, t1, base, tiled, tile, overlap, pred = sys.argv[1:]
n = len([f for f in os.listdir(pred) if f.lower().endswith('.png')])
st = json.load(open(os.path.join(run_dir, 'gpu_stats.json')))
peak = max(int(x) for x in open(os.path.join(run_dir, 'vram_samples.csv')).read().split())
wall = float(t1) - float(t0)
extra = {'tiled': int(tiled), 'tile': int(tile), 'tile_overlap': int(overlap),
         'inference_wall_s': round(wall, 1), 'inference_wall_s_per_image': round(wall / n, 4),
         'baseline_vram_nvidia_smi_mib': int(base), 'peak_vram_nvidia_smi_mib': peak,
         'peak_vram_nvidia_smi_delta_mib': peak - int(base)}
extra.update({k: (round(v, 4) if isinstance(v, float) else v) for k, v in st.items()})
extra['forward_s_per_image'] = round(st['forward_s_total'] / n, 4)  # model forward only (sum over tiles)
json.dump(extra, open(os.path.join(run_dir, 'extra.json'), 'w'), indent=2)
print(json.dumps(extra, indent=2))
PY

# ---- 2. evaluation ----
echo "== evaluation"
python "$BTL/scripts/eval_psnr_ssim.py" \
  --pred_dir "$PRED" --gt_dir "$DATA/test/GoPro/target" --input_dir "$DATA/test/GoPro/input" \
  --out_dir "$RUN_DIR" --extra_json "$RUN_DIR/extra.json"
echo "== done. images: $(pwd)/$PRED"
