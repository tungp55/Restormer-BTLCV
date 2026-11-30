#!/usr/bin/env bash
# GoPro evaluation of a baseline (MPRNet / NAFNet), same protocol as E03/E04: inference + PSNR/SSIM in ONE attempt.
# Counterpart of scripts/e03_gopro_eval.sh (which is hard-wired to Restormer). Run it through scripts/run.sh, env `restormer`:
#
#   scripts/run.sh -n "<note>" E06_gopro_eval_mprnet -- env MODEL=mprnet PRECISION=fp16 bash scripts/baseline_gopro_eval.sh
#   scripts/run.sh -n "<note>" E07_gopro_eval_nafnet -- env MODEL=nafnet TLC=1 PRECISION=fp16 bash scripts/baseline_gopro_eval.sh
#
# Env: MODEL (mprnet|nafnet)  PRECISION (fp32|fp16, default fp16)  TLC (1 = NAFNet with TLC)
#      TILE (0 = full frame, default)  OVERLAP (64)  FILE_LIST (abs path; inference AND evaluation on that subset only)
#      PAPER_PSNR PAPER_SSIM (published numbers of the model, for the *_delta_vs_paper keys; default MPRNet 32.66 / 0.959)
# Output images: BTL/baselines/results/<EXP_ID>/<ATTEMPT>/GoPro/ (not in git).
# metrics.json = eval_psnr_ssim.py metrics + stats of test_baseline_deblur.py (protocol, params_M, gflops_256, s_per_image,
# forward_s_per_image, peak VRAM torch / nvidia-smi).
set -euo pipefail

BTL="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${RUN_DIR:?must be run through scripts/run.sh}"
: "${MODEL:?set MODEL=mprnet|nafnet}"
PAPER_PSNR="${PAPER_PSNR:-32.66}"; PAPER_SSIM="${PAPER_SSIM:-0.959}"
PRECISION="${PRECISION:-fp16}"; TILE="${TILE:-0}"; OVERLAP="${OVERLAP:-64}"; TLC="${TLC:-0}"; FILE_LIST="${FILE_LIST:-}"
DATA="$BTL/Restormer/Motion_Deblurring/Datasets"      # test/GoPro/{input,target}, the same 1111 pairs as E03/E04
RES="$BTL/baselines/results/$EXP_ID/$ATTEMPT"
export TQDM_MININTERVAL=60                            # keep stdout.log readable

ARGS=(--model "$MODEL" --input_dir "$DATA" --result_dir "$RES" --precision "$PRECISION" --tile "$TILE" --tile_overlap "$OVERLAP"
      --stats_json "$RUN_DIR/extra.json")
[[ "$TLC" == 1 ]] && ARGS+=(--tlc)
EVAL_ARGS=()
[[ -n "$FILE_LIST" ]] && { ARGS+=(--file_list "$FILE_LIST"); EVAL_ARGS+=(--file_list "$FILE_LIST"); }

# ---- 1. inference (GPU), nvidia-smi sampled every 250 ms for the VRAM peak (includes the ~0.2 GiB CUDA context) ----
BASE_MIB=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 250 > "$RUN_DIR/vram_samples.csv" &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null || true' EXIT
echo "== inference: model=$MODEL precision=$PRECISION tlc=$TLC tile=$TILE overlap=$OVERLAP file_list=${FILE_LIST:-all} -> $RES/GoPro | baseline VRAM ${BASE_MIB} MiB"
python "$BTL/scripts/test_baseline_deblur.py" "${ARGS[@]}"
kill $SAMPLER 2>/dev/null || true; trap - EXIT; sleep 0.5

python - "$RUN_DIR" "$BASE_MIB" <<'PY'
import json, os, sys
run_dir, base = sys.argv[1], int(sys.argv[2])
p = os.path.join(run_dir, 'extra.json')
e = json.load(open(p))
peak = max(int(x) for x in open(os.path.join(run_dir, 'vram_samples.csv')).read().split())
e.update(baseline_vram_nvidia_smi_mib=base, peak_vram_nvidia_smi_mib=peak, peak_vram_nvidia_smi_delta_mib=peak - base)
json.dump(e, open(p, 'w'), indent=2)
print(json.dumps(e, indent=2))
PY

# ---- 2. evaluation (same script, same GT, same blurry-input baseline as E03/E04); 4 workers to keep RAM low ----
echo "== evaluation"
python "$BTL/scripts/eval_psnr_ssim.py" --workers 4 --paper_psnr "$PAPER_PSNR" --paper_ssim "$PAPER_SSIM" \
  --pred_dir "$RES/GoPro" --gt_dir "$DATA/test/GoPro/target" --input_dir "$DATA/test/GoPro/input" \
  --out_dir "$RUN_DIR" --extra_json "$RUN_DIR/extra.json" "${EVAL_ARGS[@]}"
echo "== done. images: $RES/GoPro"
