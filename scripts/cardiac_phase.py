"""ECG-free cardiac phase for every frame of every recording (retrospective self-gating).

Systolic beats are detected as sharp drops in the whole-slice displacement (channel domain, deep bands),
recordings are placed on one clock with a fixed dead time, and each frame gets a phase in [0, 1) between
consecutive beats (see vsnc/beat_phase.py). A control phase from a fixed 0.6 s rhythm on the same clock is
saved alongside it.

    python -I scripts/cardiac_phase.py --features work/features --out work/beat_phase.npz
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vsnc.beat_phase import deep_velocity, gated_phase  # noqa: E402

CONTROL_PERIOD_S = 0.6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", default="work/beat_phase.npz")
    ap.add_argument("--gap-ms", type=float, default=75.0, help="dead time assumed between consecutive recordings")
    a = ap.parse_args()
    F = Path(a.features)
    cfg = json.loads((F / "acq_config.json").read_text())
    fs = cfg["frame_rate_hz"]; um = cfg["speed_of_sound_m_s"] / (4 * np.pi * cfg["tx_freq_hz"]) * 1e6
    files = sorted(F.glob("acq[0-9][0-9][0-9].npz"))
    acq = np.array([int(f.stem[3:]) for f in files])
    chan_lag1 = np.stack([np.load(f)["chan_lag1"] for f in files])
    v = deep_velocity(chan_lag1, um, fs)
    ph = gated_phase(v, fs, gap_s=a.gap_ms / 1e3)
    n_frames = v.shape[1] + 1
    t = ph["starts"][:, None] + np.arange(n_frames)[None, :] / fs
    ctrl = ((t / CONTROL_PERIOD_S) % 1).astype(np.float32)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, acq=acq, phase=ph["phase"], phase_ctrl=ctrl)
    print(json.dumps(dict(recordings=len(acq), bpm=round(60 / ph["T"], 1), beats_detected=ph["n_detected"],
                          beats_inferred=ph["n_inferred"], frames_with_phase=float(np.isfinite(ph["phase"]).mean()))))


if __name__ == "__main__":
    main()
