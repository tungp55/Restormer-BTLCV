#!/usr/bin/env bash
# E16d: run the OFFICIAL Restormer scripts as they are (Restormer/Denoising/test_gaussian_color_denoising.py and
# evaluate_gaussian_color_denoising.py, unmodified) and compare their output PNGs and PSNR with our wrapper (E16 / E16b).
#
#   scripts/run.sh -C Restormer/Denoising -n "..." E16d_official_script_check -- bash ../../scripts/p5_official_check.sh
#
# Only CBSD68, Kodak and McMaster are given to the official test script (through a temp dir of symlinks): the official
# script runs the WHOLE image in fp32, which does not fit an 8 GB GPU for most of Urban100.  Consequences:
#  * the official evaluate script stops with an AssertionError at Urban100 ("Predicted files not found") AFTER it printed the
#    9 numbers (3 datasets x 3 sigmas) -> expected, tolerated here;
#  * non_blind: the official script builds its YAML name from the whole --sigmas string ('...Sigma15,25,50.yml' does not
#    exist), so it only works with ONE sigma per call; we check sigma 25 only.
set -uo pipefail
BTL="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${RUN_DIR:?must be run through scripts/run.sh}"
cd "$BTL/Restormer/Denoising"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
for d in CBSD68 Kodak McMaster; do ln -s "$PWD/Datasets/test/$d" "$TMP/$d"; done
export PYTHONDONTWRITEBYTECODE=1
free -h | head -2
rm -rf results/Gaussian_Color_Denoising   # official output location; recreated below (only ever written by this experiment)
echo "== official test, blind, sigmas 15,25,50"
python test_gaussian_color_denoising.py --model_type blind --sigmas 15,25,50 --input_dir "$TMP/" || exit 1
echo "== official test, non_blind, sigma 25"
python test_gaussian_color_denoising.py --model_type non_blind --sigmas 25 --input_dir "$TMP/" || exit 1
echo "== official evaluate, blind (AssertionError at Urban100 expected)"
python evaluate_gaussian_color_denoising.py --model_type blind --sigmas 15,25,50 2>&1 | tee "$RUN_DIR/official_eval_blind.txt"
echo "== official evaluate, non_blind sigma 25 (AssertionError at Urban100 expected)"
python evaluate_gaussian_color_denoising.py --model_type non_blind --sigmas 25 2>&1 | tee "$RUN_DIR/official_eval_nonblind.txt"
echo "== compare with the wrapper outputs"
python "$BTL/scripts/p5_compare_official.py" --out "$RUN_DIR/metrics.json"
