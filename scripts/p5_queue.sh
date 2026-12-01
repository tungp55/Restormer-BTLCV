#!/usr/bin/env bash
# P5 queue: the experiments after E16, strictly one after the other (ONE GPU job at a time), each through scripts/run.sh.
# E16 (Restormer blind, fp32) was started by hand:
#   scripts/run.sh -n "..." -s 0 E16_gaussian_color_restormer_blind -- env MODEL=restormer_blind OOM_FALLBACK=fp16 bash scripts/p5_denoise_eval.sh
# Usage: conda run --no-capture-output -n restormer bash scripts/p5_queue.sh   (log: logs/p5_queue.log)
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
run() { echo "[$(date '+%F %T')] queue: $*"; scripts/run.sh "$@" || echo "[$(date '+%F %T')] queue: FAILED (exit $?): $2"; free -h | head -2; }

run -n "Restormer NON-blind color denoising: one checkpoint per sigma (gaussian_color_denoising_sigma{15,25,50}.pth); same data/protocol as E16" -s 0 \
    E16b_gaussian_color_restormer_nonblind -- env MODEL=restormer_sigma OOM_FALLBACK=fp16 bash scripts/p5_denoise_eval.sh
run -n "BASELINE DRUNet-color (DPIR @15bca3f, drunet_color.pth), official DPIR inference (4 overlapping quadrants, refield 64), model told sigma; same noise/seed/metric as E16" -s 0 \
    E17_gaussian_color_drunet -- env MODEL=drunet DRUNET_MODE=onesplit bash scripts/p5_denoise_eval.sh
run -C Restormer/Denoising -n "official Restormer test+evaluate scripts as-is (blind sigma 15/25/50, non-blind sigma 25; CBSD68/Kodak/McMaster) vs our wrapper (E16/E16b)" -s 0 \
    E16d_official_script_check -- bash ../../scripts/p5_official_check.sh
run -n "Restormer blind, fp16 autocast on ALL images (precision check vs E16 fp32 / mixed)" -s 0 \
    E16c_gaussian_color_restormer_blind_fp16 -- env MODEL=restormer_blind PRECISION=fp16 bash scripts/p5_denoise_eval.sh
run -n "DRUNet whole image in one forward (replicate pad to a multiple of 8) instead of the official quadrants; check of the inference protocol" -s 0 \
    E17b_gaussian_color_drunet_fullimage -- env MODEL=drunet DRUNET_MODE=full bash scripts/p5_denoise_eval.sh
run -n "Kodak24 as the 500x500 centre crop of the cszn/FFDNet repo (NOT the original 768x512): Restormer blind; shows why the published numbers need the original" -s 0 \
    E18_kodak500crop_restormer_blind -- env MODEL=restormer_blind DATASETS=Kodak500_ffdnet_crop bash scripts/p5_denoise_eval.sh
run -n "Kodak24 500x500 centre crop (cszn/FFDNet repo): DRUNet" -s 0 \
    E18b_kodak500crop_drunet -- env MODEL=drunet DATASETS=Kodak500_ffdnet_crop bash scripts/p5_denoise_eval.sh
echo "[$(date '+%F %T')] queue: done"
