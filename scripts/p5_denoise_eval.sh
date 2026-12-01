#!/usr/bin/env bash
# P5 Gaussian colour denoising: one attempt = inference + metrics for ONE model on several datasets and sigmas (scripts/test_gaussian_denoise.py).
# Run it through scripts/run.sh, env `restormer`, ONE GPU job at a time (check `free -h` first):
#
#   scripts/run.sh -n "<note>" E16_gaussian_color_restormer_blind -- env MODEL=restormer_blind OOM_FALLBACK=fp16 bash scripts/p5_denoise_eval.sh
#   scripts/run.sh -n "<note>" E17_gaussian_color_drunet          -- env MODEL=drunet bash scripts/p5_denoise_eval.sh
#
# Env: MODEL (restormer_blind|restormer_sigma|drunet)   SIGMAS (15,25,50)   DATASETS (CBSD68,Kodak,McMaster,Urban100)
#      PRECISION (fp32|fp16, default fp32)   OOM_FALLBACK (fp16 = retry an image in fp16 if fp32 does not fit; default none)
#      DRUNET_MODE (onesplit = official DPIR | full)   DATA_ROOT (default Restormer/Denoising/Datasets/test)
# Output images: Restormer/Denoising/results/<EXP_ID>/<ATTEMPT>/<dataset>/<sigma>/ (Restormer) or
#                baselines/results/<EXP_ID>/<ATTEMPT>/<dataset>/<sigma>/ (baselines); not in git.
# $RUN_DIR gets per_image.csv + metrics.json (see test_gaussian_denoise.py).
set -euo pipefail

BTL="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${RUN_DIR:?must be run through scripts/run.sh}"
: "${MODEL:?set MODEL=restormer_blind|restormer_sigma|drunet}"
SIGMAS="${SIGMAS:-15,25,50}"; DATASETS="${DATASETS:-CBSD68,Kodak,McMaster,Urban100}"
PRECISION="${PRECISION:-fp32}"; DRUNET_MODE="${DRUNET_MODE:-onesplit}"
DATA_ROOT="${DATA_ROOT:-$BTL/Restormer/Denoising/Datasets/test}"
if [[ "$MODEL" == drunet ]]; then BASE="$BTL/baselines/results"; else BASE="$BTL/Restormer/Denoising/results"; fi
RES="$BASE/$EXP_ID/$ATTEMPT"

ARGS=(--model "$MODEL" --sigmas "$SIGMAS" --datasets "$DATASETS" --data_root "$DATA_ROOT" --result_dir "$RES"
      --precision "$PRECISION" --drunet_mode "$DRUNET_MODE")
[[ -n "${OOM_FALLBACK:-}" ]] && ARGS+=(--oom_fallback "$OOM_FALLBACK")
echo "== $MODEL sigmas=$SIGMAS datasets=$DATASETS precision=$PRECISION oom_fallback=${OOM_FALLBACK:-none} drunet_mode=$DRUNET_MODE -> $RES"
free -h | head -2
python "$BTL/scripts/test_gaussian_denoise.py" "${ARGS[@]}"
