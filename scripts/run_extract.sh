#!/usr/bin/env bash
# CPU-only feature extraction for all 216 recordings (streams the public HDF5; ~1-1.5 min per recording).
#   bash scripts/run_extract.sh               # recordings 0-215
#   bash scripts/run_extract.sh 40 120        # a sub-range
#   MODE=compact bash scripts/run_extract.sh  # force compact features (or MODE=full)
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
LOG=work/extract.log

KEEP_AWAKE=""
if command -v caffeinate >/dev/null 2>&1; then KEEP_AWAKE="caffeinate -i"; fi   # macOS: no idle sleep

# Choose the extractor: full features need ~6 GB RAM and ~13 GB disk; compact needs ~2.5 GB RAM and ~3 GB disk.
if [ "$(uname)" = "Darwin" ]; then RAM_GB=$(( $(sysctl -n hw.memsize) / 1073741824 ));
else RAM_GB=$(( $(awk '/MemTotal/ {print $2}' /proc/meminfo) / 1048576 )); fi
FREE_GB=$(df -Pk . | awk 'NR==2 {print int($4/1048576)}')
MODE=${MODE:-auto}
if [ "$MODE" = "auto" ]; then
  if [ "$RAM_GB" -ge 12 ] && [ "$FREE_GB" -ge 16 ]; then MODE=full; else MODE=compact; fi
fi
EXTRACTOR=scripts/extract_features.py; [ "$MODE" = "compact" ] && EXTRACTOR=scripts/extract_features_lowmem.py
echo "RAM ${RAM_GB} GB, free disk ${FREE_GB} GB -> ${MODE} features (${EXTRACTOR})" | tee -a "$LOG"

for attempt in 1 2 3 4 5 6 7 8 9 10; do
  echo "=== attempt $attempt $(date) ===" | tee -a "$LOG"
  if $KEEP_AWAKE python -I "$EXTRACTOR" configs/default.toml --start "$START" --stop "$STOP" 2>&1 | tee -a "$LOG"; then
    if [ "$(ls work/features/acq[0-9][0-9][0-9].npz 2>/dev/null | wc -l)" -ge $((STOP - START)) ]; then
      echo "=== all done $(date) ===" | tee -a "$LOG"; exit 0
    fi
  fi
  echo "interrupted; retrying in 60 s" | tee -a "$LOG"; sleep 60
done
echo "gave up after 10 attempts; rerun the script to continue" | tee -a "$LOG"
