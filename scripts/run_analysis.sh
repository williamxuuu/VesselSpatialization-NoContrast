#!/usr/bin/env bash
# Everything after feature extraction: per-recording maps, cardiac phase, heartbeat-locked maps, bundle, analyses.
#   bash scripts/run_analysis.sh            # needs work/features (scripts/run_extract.sh)
# The arterial-flow analysis also needs work/blood (scripts/run_blood.sh, which uses work/beat_phase.npz from here)
# and is skipped until that exists.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d .venv ] && source .venv/bin/activate
F=work/features; B=work/bundle
python -I scripts/per_recording_maps.py --features "$F" --out work/perrec
python -I scripts/cardiac_phase.py --features "$F" --out work/beat_phase.npz
python -I scripts/beat_locked_maps.py --features "$F" --phase work/beat_phase.npz --out work/beatlocked
python -I scripts/build_bundle.py --work work --out "$B"
python -I scripts/analyze_motion_maps.py --bundle "$B" --features "$F"
python -I scripts/analyze_cardiac_gating.py --bundle "$B" --features "$F"
python -I scripts/analyze_pulse_timing.py --bundle "$B" --features "$F"
python -I scripts/analyze_forward_model.py --bundle "$B" --features "$F"
if [ -d work/blood ] && [ "$(ls work/blood/blood_[0-9][0-9][0-9].npz 2>/dev/null | wc -l)" -ge 216 ]; then
  python -I scripts/analyze_arterial_flow.py --blood work/blood --bundle "$B" --features "$F"
else
  echo "work/blood incomplete: run scripts/run_blood.sh, then: python -I scripts/analyze_arterial_flow.py --blood work/blood --bundle $B --features $F"
fi
