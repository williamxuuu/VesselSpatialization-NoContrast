"""Heartbeat-locked local tissue motion per recording (resumable).

For each recording: tissue displacement (Kasai), linear trend removed, bulk translation and uniform strain removed
(best-fit plane per frame), then projected onto the cardiac phase (1st and 2nd harmonic). The same projection on the
0.6 s control rhythm is saved alongside. Writes ``bl_NNN.npz`` (~0.8 MB) per recording.

    python -I scripts/beat_locked_maps.py --features work/features --phase work/beat_phase.npz --out work/beatlocked
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vsnc import per_recording as pr  # noqa: E402
from vsnc.cardiac import remove_affine  # noqa: E402


def lock(loc, gmean, ph):
    ok = np.isfinite(ph); n = int(ok.sum()); out = {}
    for h in (1, 2):
        w = np.zeros(len(ph), np.complex64); w[ok] = np.exp(-2j * np.pi * h * ph[ok])
        out[f"h{h}"] = ((2.0 / max(n, 1)) * np.tensordot(w, loc, axes=([0], [0]))).astype(np.complex64)
        out[f"g{h}"] = complex((2.0 / max(n, 1)) * np.dot(w, gmean))
    out["nvalid"] = n
    return out


def main():
    ap = argparse.ArgumentParser()
    for k in ("--features", "--phase", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--budget", type=float, default=float("inf"), help="optional time limit in seconds")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args(); t0 = time.time()
    F, O = Path(a.features), Path(a.out); O.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((F / "acq_config.json").read_text()); g = np.load(F / "grid.npz")
    z_mm, x_mm = g["z_m"] * 1e3, g["x_m"] * 1e3
    um = cfg["speed_of_sound_m_s"] / (4 * np.pi * cfg["tx_freq_hz"]) * 1e6
    P = np.load(a.phase); done = 0
    for i, acq in enumerate(P["acq"]):
        if i % a.nshards != a.shard or (O / f"bl_{acq:03d}.npz").exists():
            continue
        if time.time() - t0 > a.budget:
            break
        z = np.load(F / f"acq{acq:03d}.npz")
        feat = {"tis_dphase": z["tis_dphase"]} if "tis_dphase" in z.files else {"tis_lag1": z["tis_lag1"]}
        d = pr._detrend(pr.recording_displacement(feat, um, (5, 5)))
        gmean = d.reshape(d.shape[0], -1).mean(1)
        loc = remove_affine(d, z_mm, x_mm)
        out = {}
        for name, ph in (("beat", P["phase"][i]), ("ctrl", P["phase_ctrl"][i])):
            out.update({f"{name}_{k}": v for k, v in lock(loc, gmean, ph).items()})
        np.savez(O / f"bl_{acq:03d}.npz", acq=acq, **out)
        done += 1
    print(json.dumps(dict(done=done, seconds=round(time.time() - t0))))


if __name__ == "__main__":
    main()
