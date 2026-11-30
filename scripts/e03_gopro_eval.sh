#!/usr/bin/env bash
# GoPro evaluation driver (E03, reused by E04/E05): inference + PSNR/SSIM evaluation, in ONE attempt.
#
# Usage (inside scripts/run.sh, cwd = Restormer/Motion_Deblurring, env `restormer` active):
#   scripts/run.sh -C Restormer/Motion_Deblurring -n "<note>" E03_gopro_eval_pretrained -- \
#       bash ../../scripts/e03_gopro_eval.sh full                      # test.py unchanged (fp32, full frame; OOMs on 8 GB)
#   ... -- bash ../../scripts/e03_gopro_eval.sh tiled                  # tiled (env TILE=720 OVERLAP=64)
#   ... -- env PRECISION=fp16 bash ../../scripts/e03_gopro_eval.sh fullframe   # E04: no tiling, fp16 autocast
#   ... -- env TILE=256 OVERLAP=32 FILE_LIST=<abs path> bash ../../scripts/e03_gopro_eval.sh tiled   # E05
#
# Modes : full      Motion_Deblurring/test.py, unchanged (fp32 only)
#         tiled     scripts/test_motion_deblur_tiled.py with --tile/--tile_overlap
#         fullframe scripts/test_motion_deblur_tiled.py --full_frame (one forward pass per image, like test.py)
# Env   : TILE (720) OVERLAP (64)   tiled only
#         PRECISION (fp32|fp16)     fp16 = autocast, tiled/fullframe only
#         FILE_LIST                 absolute path of a text file with image stems -> inference AND evaluation on that subset only
#         WEIGHTS, NET_CONFIG       (P3) absolute paths of a checkpoint and of the YAML (network_g) it was trained with; default: pretrained Restormer
#         LAST_WINDOW (shift|partial)  tiled only: layout of the last window of an axis (default shift = E03-E05; partial = E08b,
#                                   with OVERLAP=0 strictly disjoint windows); see scripts/test_motion_deblur_tiled.py
#
# Images go to  Restormer/Motion_Deblurring/results/<EXP_ID>/<ATTEMPT>/GoPro/  (one folder per attempt,
# so a failed/partial attempt never mixes with a later one).
# Adds to metrics.json: tile, overlap, precision, wall time, per-image time (s_per_image), model-forward time, peak VRAM
# (torch + nvidia-smi). s_per_image = mean time of the in-script image loop (read, pad, forward(s), blend, PNG write; model
# loading excluded); inference_wall_s_per_image = whole python process incl. start-up (the definition used in E03).
set -euo pipefail

MODE="${1:-full}"
BTL="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${RUN_DIR:?must be run through scripts/run.sh}"
EXP_ID="${EXP_ID:-E03_gopro_eval_pretrained}"
ATTEMPT="${ATTEMPT:-$(basename "$RUN_DIR")}"
PRECISION="${PRECISION:-fp32}"
FILE_LIST="${FILE_LIST:-}"
LAST_WINDOW="${LAST_WINDOW:-shift}"
DATA=./Datasets
RES="./results/$EXP_ID/$ATTEMPT"           # test.py appends /GoPro
PRED="$RES/GoPro"
export TQDM_MININTERVAL=60                 # keep stdout.log readable (tqdm uses \r)

EXTRA_ARGS=(--precision "$PRECISION" --timing_json "$RUN_DIR/timing.json")
[[ -n "$FILE_LIST" ]] && EXTRA_ARGS+=(--file_list "$FILE_LIST")
[[ -n "${WEIGHTS:-}" ]] && EXTRA_ARGS+=(--weights "$WEIGHTS")
[[ -n "${NET_CONFIG:-}" ]] && EXTRA_ARGS+=(--config "$NET_CONFIG")
case "$MODE" in
  full)  [[ "$PRECISION" == fp32 && -z "$FILE_LIST" ]] || { echo "mode 'full' (unchanged test.py) supports only fp32 and no FILE_LIST" >&2; exit 2; }
         TEST=(test.py --input_dir "$DATA" --result_dir "$RES" --dataset GoPro); TILED=0; TILE=0; OVERLAP=0 ;;
  tiled) TILE="${TILE:-720}"; OVERLAP="${OVERLAP:-64}"; TILED=1
         TEST=("$BTL/scripts/test_motion_deblur_tiled.py" --input_dir "$DATA" --result_dir "$RES" --dataset GoPro
               --tile "$TILE" --tile_overlap "$OVERLAP" --last_window "$LAST_WINDOW" "${EXTRA_ARGS[@]}") ;;
  fullframe) TILED=0; TILE=0; OVERLAP=0
         TEST=("$BTL/scripts/test_motion_deblur_tiled.py" --input_dir "$DATA" --result_dir "$RES" --dataset GoPro
               --full_frame "${EXTRA_ARGS[@]}") ;;
  *) echo "mode must be full|tiled|fullframe" >&2; exit 2 ;;
esac

# ---- 1. inference (GPU) with nvidia-smi sampling ----
BASE_MIB=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 250 > "$RUN_DIR/vram_samples.csv" &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null || true' EXIT
echo "== inference ($MODE, precision=$PRECISION, tile=$TILE, overlap=$OVERLAP, file_list=${FILE_LIST:-all}) -> $PRED | baseline VRAM ${BASE_MIB} MiB"
T0=$(date +%s.%N)
python "$BTL/scripts/gpu_stats_wrapper.py" --out "$RUN_DIR/gpu_stats.json" "${TEST[@]}"
T1=$(date +%s.%N)
kill $SAMPLER 2>/dev/null || true; trap - EXIT; sleep 0.5

python - "$RUN_DIR" "$T0" "$T1" "$BASE_MIB" "$TILED" "$TILE" "$OVERLAP" "$PRED" "$MODE" "$PRECISION" "$FILE_LIST" "$LAST_WINDOW" <<'PY'
import json, os, sys
run_dir, t0, t1, base, tiled, tile, overlap, pred, mode, precision, file_list, last_window = sys.argv[1:]
n = len([f for f in os.listdir(pred) if f.lower().endswith('.png')])
st = json.load(open(os.path.join(run_dir, 'gpu_stats.json')))
tpath = os.path.join(run_dir, 'timing.json')
tm = json.load(open(tpath)) if os.path.exists(tpath) else {}
peak = max(int(x) for x in open(os.path.join(run_dir, 'vram_samples.csv')).read().split())
wall = float(t1) - float(t0)
extra = {'mode': mode, 'tiled': int(tiled), 'tile': int(tile), 'tile_overlap': int(overlap), 'overlap': int(overlap),
         'precision': precision, 'last_window': last_window if tiled == '1' else None, 'file_list': file_list or None, 'n_inference_images': n,
         'weights': os.environ.get('WEIGHTS') or None, 'net_config': os.environ.get('NET_CONFIG') or None,
         'inference_wall_s': round(wall, 1), 'inference_wall_s_per_image': round(wall / n, 4),
         's_per_image': round(tm['loop_s_per_image'], 4) if tm else round(wall / n, 4),
         'baseline_vram_nvidia_smi_mib': int(base), 'peak_vram_nvidia_smi_mib': peak,
         'peak_vram_nvidia_smi_delta_mib': peak - int(base)}
extra.update({k: (round(v, 4) if isinstance(v, float) else v) for k, v in st.items()})
extra.update({k: (round(v, 4) if isinstance(v, float) else v) for k, v in tm.items() if k != 'n_images'})
extra['forward_s_per_image'] = round(st['forward_s_total'] / n, 4)  # model forward only (sum over tiles)
json.dump(extra, open(os.path.join(run_dir, 'extra.json'), 'w'), indent=2)
print(json.dumps(extra, indent=2))
PY

# ---- 2. evaluation ----
echo "== evaluation"
EVAL_ARGS=()
[[ -n "$FILE_LIST" ]] && EVAL_ARGS+=(--file_list "$FILE_LIST")
python "$BTL/scripts/eval_psnr_ssim.py" \
  --pred_dir "$PRED" --gt_dir "$DATA/test/GoPro/target" --input_dir "$DATA/test/GoPro/input" \
  --out_dir "$RUN_DIR" --extra_json "$RUN_DIR/extra.json" "${EVAL_ARGS[@]}"
echo "== done. images: $(pwd)/$PRED"
