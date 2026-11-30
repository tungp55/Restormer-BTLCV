#!/usr/bin/env bash
# Run a command as one attempt of an experiment, with full logging.
#
# Usage (activate the env first, e.g. `conda activate restormer`):
#   scripts/run.sh [options] <EXP_ID> -- <command ...>
#
# Options:
#   -C DIR          working directory for the command (default: current dir)
#   -c FILE         config file to snapshot into the attempt folder
#   -n "NOTE"       short note stored in meta.json / experiments.csv
#   -s SEED         seed (informational, stored in meta/csv)
#   -r ATTEMPT      resume_from: previous attempt folder name (informational)
#
# Creates runs/<EXP_ID>/<YYYY-mm-dd_HH-MM-SS>/ with:
#   command.sh, config.yml (if -c), env.txt, meta.json, stdout.log (timestamped lines)
# The command sees $RUN_DIR (absolute path of the attempt folder) and may write
# metrics.json (flat JSON of numbers, e.g. {"psnr": 32.9, "ssim": 0.96}) and per_image.csv there.
# One row per attempt is appended to results/experiments.csv. runs/<EXP_ID>/latest points to it.
set -uo pipefail

BTL="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKDIR="$PWD"; CONFIG=""; NOTE=""; SEED=""; RESUME=""
while getopts "C:c:n:s:r:" opt; do
  case $opt in
    C) WORKDIR="$(cd "$OPTARG" && pwd)" ;;
    c) CONFIG="$(realpath "$OPTARG")" ;;
    n) NOTE="$OPTARG" ;;
    s) SEED="$OPTARG" ;;
    r) RESUME="$OPTARG" ;;
    *) sed -n '2,20p' "$0"; exit 2 ;;
  esac
done
shift $((OPTIND - 1))
EXP_ID="${1:?missing EXP_ID}"; shift
[[ "${1:-}" == "--" ]] && shift
[[ $# -gt 0 ]] || { echo "missing command after --" >&2; exit 2; }
[[ "$EXP_ID" =~ ^E[0-9]{2,}[a-z]?_[A-Za-z0-9_]+$ ]] || { echo "EXP_ID must look like E03_gopro_eval" >&2; exit 2; }

ATTEMPT="$(date +%Y-%m-%d_%H-%M-%S)"
EXP_DIR="$BTL/runs/$EXP_ID"
export RUN_DIR="$EXP_DIR/$ATTEMPT"
mkdir -p "$RUN_DIR" "$BTL/results"
[[ -f "$EXP_DIR/notes.md" ]] || printf '# %s\n\n## Mục đích\n\n## Nhận xét qua các lần chạy\n' "$EXP_ID" > "$EXP_DIR/notes.md"
ln -sfn "$ATTEMPT" "$EXP_DIR/latest"

# --- snapshot command / config / environment ---
{
  echo "#!/usr/bin/env bash"
  echo "# $EXP_ID / $ATTEMPT"
  echo "cd $(printf '%q' "$WORKDIR")"
  printf '%q ' "$@"; echo
} > "$RUN_DIR/command.sh"
[[ -n "$CONFIG" ]] && cp "$CONFIG" "$RUN_DIR/config.yml"
{
  echo "date: $(date --iso-8601=seconds)"
  echo "host: $(hostname)"
  echo "user: $(whoami)"
  echo "cwd: $WORKDIR"
  echo "conda_env: ${CONDA_DEFAULT_ENV:-none}"
  echo "python: $(command -v python) $(python --version 2>&1)"
  python -c "import torch; print('torch:', torch.__version__, '| cuda:', torch.version.cuda, '| gpu:', torch.cuda.get_device_name() if torch.cuda.is_available() else 'none')" 2>&1
  echo "btl_git: $(git -C "$BTL" rev-parse --short HEAD 2>/dev/null || echo none) dirty=$(git -C "$BTL" status --porcelain 2>/dev/null | wc -l)"
  echo "restormer_git: $(git -C "$BTL/Restormer" rev-parse --short HEAD 2>/dev/null) local_changes=$(git -C "$BTL/Restormer" status --porcelain --untracked-files=no 2>/dev/null | wc -l)"
  echo; echo "== nvidia-smi"; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>&1
  echo; echo "== git diff Restormer"; git -C "$BTL/Restormer" diff --stat 2>/dev/null
  echo; echo "== pip freeze"; python -m pip freeze 2>/dev/null
} > "$RUN_DIR/env.txt"

START_EPOCH=$(date +%s); START_ISO=$(date --iso-8601=seconds)
meta() {  # meta <status> <exit_code> <end_iso> <duration_s>
  python - "$@" <<'PY'
import json, os, sys
status, code, end, dur = sys.argv[1:5]
e = os.environ
m = dict(exp_id=e['EXP_ID'], attempt=e['ATTEMPT'], start=e['START_ISO'], end=end or None,
         duration_s=int(dur) if dur else None, status=status,
         exit_code=int(code) if code else None, seed=e['SEED'] or None,
         resume_from=e['RESUME'] or None, note=e['NOTE'], cwd=e['WORKDIR'])
json.dump(m, open(os.path.join(e['RUN_DIR'], 'meta.json'), 'w'), indent=2, ensure_ascii=False)
PY
}
export BTL EXP_ID ATTEMPT START_ISO SEED RESUME NOTE WORKDIR
meta running "" "" ""

echo "[$(date '+%F %T')] >>> $EXP_ID / $ATTEMPT  (log: $RUN_DIR/stdout.log)"
INTERRUPTED=0
trap 'INTERRUPTED=1' INT TERM
(
  cd "$WORKDIR" && "$@"
) 2>&1 | while IFS= read -r line; do printf '[%(%Y-%m-%d %H:%M:%S)T] %s\n' -1 "$line"; done | tee "$RUN_DIR/stdout.log"
CODE=${PIPESTATUS[0]}
trap - INT TERM

END_EPOCH=$(date +%s); END_ISO=$(date --iso-8601=seconds); DUR=$((END_EPOCH - START_EPOCH))
if [[ $INTERRUPTED -eq 1 ]]; then STATUS=interrupted; elif [[ $CODE -eq 0 ]]; then STATUS=ok; else STATUS=failed; fi
meta "$STATUS" "$CODE" "$END_ISO" "$DUR"

# --- append one row to results/experiments.csv ---
python - <<'PY'
import csv, json, os
e = os.environ
run_dir, btl = e['RUN_DIR'], e['BTL']
meta = json.load(open(os.path.join(run_dir, 'meta.json')))
mpath = os.path.join(run_dir, 'metrics.json')
metrics = json.load(open(mpath)) if os.path.exists(mpath) else {}
fields = ['exp_id', 'attempt', 'start', 'end', 'duration_s', 'status', 'exit_code', 'valid',
          'seed', 'resume_from', 'metrics', 'note', 'run_dir']
row = {k: meta.get(k) for k in fields}
row['valid'] = 'yes' if meta['status'] == 'ok' else 'no'
row['metrics'] = json.dumps(metrics, ensure_ascii=False) if metrics else ''
row['run_dir'] = os.path.relpath(run_dir, btl)
out = os.path.join(btl, 'results', 'experiments.csv')
new = not os.path.exists(out)
with open(out, 'a', newline='') as f:
    w = csv.DictWriter(f, fieldnames=fields)
    if new:
        w.writeheader()
    w.writerow(row)
PY
echo "[$(date '+%F %T')] <<< $EXP_ID / $ATTEMPT  status=$STATUS exit=$CODE duration=${DUR}s"
exit "$CODE"
