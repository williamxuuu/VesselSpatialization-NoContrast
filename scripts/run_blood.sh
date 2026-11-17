#!/usr/bin/env bash
# Heartbeat-locked blood (bubble) pulsatility for all 216 recordings -> arteries vs veins.
#   bash scripts/run_blood.sh            # recordings 0-215
#   STEP=2 bash scripts/run_blood.sh     # every other recording only (about half the time)
# Needs work/beat_phase.npz (from the ECG-free heartbeat tracking). Writes ~4 MB per recording to work/blood/.
# Resumable: finished recordings are skipped, so just rerun after any interruption. Mostly limited by download speed.
set -uo pipefail
cd "$(dirname "$0")/.."
START=${1:-0}; STOP=${2:-216}; STEP=${STEP:-1}
[ -f work/beat_phase.npz ] || { echo "missing work/beat_phase.npz"; exit 1; }
PY=python3
"$PY" -c 'import sys; assert sys.version_info >= (3, 9), "need Python 3.9+"' || exit 1
if [ ! -d .venv ]; then "$PY" -m venv .venv; fi
source .venv/bin/activate
pip install -q -r requirements.txt
mkdir -p work/blood
LOG=work/blood.log
KEEP_AWAKE=""
if command -v caffeinate >/dev/null 2>&1; then KEEP_AWAKE="caffeinate -i"; fi   # macOS: no idle sleep

todo() { local n=0; for ((a=START; a<STOP; a+=STEP)); do [ -f "$(printf 'work/blood/blood_%03d.npz' "$a")" ] || n=$((n+1)); done; echo $n; }
for attempt in 1 2 3 4 5 6 7 8 9 10; do
  echo "=== attempt $attempt $(date): $(todo) recordings left ===" | tee -a "$LOG"
  $KEEP_AWAKE python -I scripts/extract_blood.py configs/full_local.toml --phase work/beat_phase.npz \
    --out work/blood --start "$START" --stop "$STOP" --step "$STEP" 2>&1 | tee -a "$LOG"
  if [ "$(todo)" -eq 0 ]; then echo "=== all done $(date) ===" | tee -a "$LOG"; exit 0; fi
  echo "some recordings failed; retrying in 60 s" | tee -a "$LOG"; sleep 60
done
echo "gave up after 10 attempts; rerun the script to continue" | tee -a "$LOG"
