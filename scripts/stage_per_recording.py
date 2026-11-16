"""Reduce each recording's features to small per-recording heartbeat results (resumable, time-boxed).

For every recording it saves ``rec_NNN.npz`` (~2 MB) with
  r2        within-recording R^2 of (trend + fc + 2fc) fits to the slice-mean motion, for each fc in R2_GRID
  rel       (len(REL_GRID), Z, X) complex64  relative local heartbeat maps (vsnc.per_recording) at each fc in REL_GRID
  g_abs     (len(REL_GRID),)  global pulse amplitude (um) per fc
  coh       phase coherence of the tissue lag-1 products (motion-quality check; low = decorrelated)
  bulk_um   RMS of the slice-mean displacement after removing its linear trend (um)
  pd_blood, bmode  for the bubble map

Run repeatedly until it reports nothing left; each call stops after ``--budget`` seconds.

    python -I scripts/stage_per_recording.py --features work/features --out work/perrec --budget 150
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

R2_GRID = np.round(np.arange(0.9, 1.701, 0.025), 3)
REL_GRID = np.round(np.arange(0.95, 1.401, 0.05), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget", type=float, default=150.0, help="stop starting new recordings after this many seconds")
    ap.add_argument("--smooth", type=int, nargs=2, default=[5, 5])
    ap.add_argument("--shard", type=int, default=0, help="this worker's index (run several in parallel)")
    ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args()
    t0 = time.time()
    fdir, odir = Path(a.features), Path(a.out)
    odir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((fdir / "acq_config.json").read_text())
    g = np.load(fdir / "grid.npz"); z_mm, x_mm = g["z_m"] * 1e3, g["x_m"] * 1e3
    fs = cfg["frame_rate_hz"]; um = cfg["speed_of_sound_m_s"] / (4 * np.pi * cfg["tx_freq_hz"]) * 1e6
    files = sorted(fdir.glob("acq[0-9][0-9][0-9].npz"))
    todo = [f for i, f in enumerate(files)
            if i % a.nshards == a.shard and not (odir / f"rec_{f.stem[3:]}.npz").exists()]
    done = 0
    for f in todo:
        if time.time() - t0 > a.budget:
            break
        z = np.load(f)
        feat = {"tis_dphase": z["tis_dphase"]} if "tis_dphase" in z.files else {"tis_lag1": z["tis_lag1"]}
        if "tis_lag1" in feat:
            l1 = feat["tis_lag1"]
            coh = float(np.abs(l1.sum(axis=(1, 2))).mean() / np.abs(l1).sum(axis=(1, 2)).mean())
        else:
            coh = float("nan")
        d = pr.recording_displacement(feat, um, tuple(a.smooth))
        gm = d.reshape(d.shape[0], -1).mean(1)
        t = np.arange(len(gm))
        bulk = float(np.std(gm - np.polyval(np.polyfit(t, gm, 1), t)))
        r2 = np.array([pr.global_fit_r2(d, fs, fc) for fc in R2_GRID], np.float32)
        rel, gabs = [], []
        for fc in REL_GRID:
            o = pr.analyze_recording(d, z_mm, x_mm, fs, fc)
            rel.append(o["rel1"].astype(np.complex64)); gabs.append(o["g_abs"])
        tmp = odir / f"rec_{f.stem[3:]}.tmp.npz"
        np.savez(tmp, acq=int(f.stem[3:]), r2=r2, r2_grid=R2_GRID, rel=np.stack(rel), rel_grid=REL_GRID,
                 g_abs=np.array(gabs, np.float32), coh=coh, bulk_um=bulk,
                 pd_blood=z["pd_blood"], bmode=z["bmode"])
        tmp.rename(odir / f"rec_{f.stem[3:]}.npz")
        done += 1
    left = len(todo) - done
    print(json.dumps(dict(done_this_call=done, remaining=left, total=len(files), seconds=round(time.time() - t0))))


if __name__ == "__main__":
    main()
