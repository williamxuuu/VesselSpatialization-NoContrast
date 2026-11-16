#!/usr/bin/env bash
# Overnight, CPU-only feature extraction for all 216 recordings.
#   bash scripts/run_full.sh            # recordings 0-215
#   bash scripts/run_full.sh 40 120     # a sub-range
# Resumable: finished recordings are skipped, so just rerun after any interruption.
set -uo pipefail
cd "$(dirname "$0")/.."
START=${1:-0}; STOP=${2:-216}

PY=python3
"$PY" -c 'import sys; assert sys.version_info >= (3, 9), "need Python 3.9+"' || exit 1
if [ ! -d .venv ]; then "$PY" -m venv .venv; fi
source .venv/bin/activate
pip install -q -r requirements.txt
mkdir -p work
LOG=work/extract_full.log

KEEP_AWAKE=""
if command -v caffeinate >/dev/null 2>&1; then KEEP_AWAKE="caffeinate -i"; fi   # macOS: no idle sleep

for attempt in 1 2 3 4 5 6 7 8 9 10; do
  echo "=== attempt $attempt $(date) ===" | tee -a "$LOG"
  if $KEEP_AWAKE python -I scripts/extract.py configs/full_local.toml --start "$START" --stop "$STOP" 2>&1 | tee -a "$LOG"; then
    if [ "$(ls work/features/acq[0-9][0-9][0-9].npz 2>/dev/null | wc -l)" -ge $((STOP - START)) ]; then
      echo "=== all done $(date) ===" | tee -a "$LOG"; exit 0
    fi
  fi
  echo "interrupted; retrying in 60 s" | tee -a "$LOG"; sleep 60
done
echo "gave up after 10 attempts; rerun the script to continue" | tee -a "$LOG"
