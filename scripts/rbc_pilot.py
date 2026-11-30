"""Pilot: suppress microbubble flashes to look for the weak red-blood-cell (RBC) Doppler signal.

After the SVD clutter filter, the blood part of the signal mixes microbubble echoes (strong, sparse in time at any one
pixel) with Doppler from red blood cells (weak, always present, roughly Gaussian). For a Gaussian signal the per-frame
power $|s|^2$ is exponentially distributed, so mean/median power = $1/\\ln 2 \\approx 1.44$; bubble flashes push the
mean far above the median. This pilot computes, per recording and pixel:

  pd_mean     mean blood power (conventional power Doppler; bubble-dominated)
  pd_med      median blood power (robust to rare bright flashes)
  pd_trim     mean of frames after removing flashes (> FLASH_K x median)
  flash_frac  fraction of frames flagged as flashes
  noise_med   median power of the highest SVD components (noise reference)
  {beat,ctrl}_rob_{mean,h1}   flash-rejected power locked to the cardiac phase / control rhythm
  {beat,ctrl}_raw_h1          same without flash rejection

    python -I scripts/rbc_pilot.py configs/default.toml --phase work/beat_phase.npz --out work/rbc --start 0 --stop 20
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_blood import beamform  # noqa: E402
from vsnc.beamform import make_grid  # noqa: E402
from vsnc.io import UltratraceSource, load_config  # noqa: E402

TISSUE_K, NOISE_FROM, FLASH_K = 24, 200, 8.0


def lock(q, ok, ph):
    """Heartbeat-locked mean and fundamental of q (F, P) using only frames where ok (F, P) and the phase are valid."""
    v = ok & np.isfinite(ph)[:, None]
    w = np.where(np.isfinite(ph), np.exp(-2j * np.pi * np.nan_to_num(ph)), 0)[:, None]
    n = v.sum(0).clip(1)
    return (np.where(v, q, 0).sum(0) / n).astype(np.float32), ((2.0 / n) * (np.where(v, q, 0) * w).sum(0)).astype(np.complex64)


def one(bf, ph_beat, ph_ctrl):
    F, Z, X = bf.shape
    A = bf.reshape(F, -1).T
    U, S, Vh = np.linalg.svd(A, full_matrices=False)
    blood = (A - (U[:, :TISSUE_K] * S[:TISSUE_K]) @ Vh[:TISSUE_K]).T          # (F, P)
    noise = ((U[:, NOISE_FROM:] * S[NOISE_FROM:]) @ Vh[NOISE_FROM:]).T
    p = np.abs(blood) ** 2
    med = np.median(p, 0)
    flash = p > FLASH_K * med[None]
    out = dict(pd_mean=p.mean(0), pd_med=med, pd_trim=np.where(flash, 0, p).sum(0) / (~flash).sum(0).clip(1),
               flash_frac=flash.mean(0), noise_med=np.median(np.abs(noise) ** 2, 0), svals=S)
    for name, ph in (("beat", ph_beat), ("ctrl", ph_ctrl)):
        out[f"{name}_rob_mean"], out[f"{name}_rob_h1"] = lock(p, ~flash, ph)
        _, out[f"{name}_raw_h1"] = lock(p, np.ones_like(flash), ph)
    return {k: (v.reshape(Z, X).astype(np.float32 if not np.iscomplexobj(v) else np.complex64) if np.size(v) == Z * X else v)
            for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("--phase", required=True); ap.add_argument("--out", default="work/rbc")
    ap.add_argument("--start", type=int, default=0); ap.add_argument("--stop", type=int, default=216)
    ap.add_argument("--budget", type=float, default=float("inf"))
    a = ap.parse_args(); t_start = time.time()
    conf = load_config(a.config); d = conf["data"]
    O = Path(a.out); O.mkdir(parents=True, exist_ok=True)
    src = UltratraceSource(d["url"], d["user_agent"], d.get("local_cache") or None)
    cfg = src.config(); grid = make_grid(cfg, conf["slice"])
    P = np.load(a.phase); row = {int(v): i for i, v in enumerate(P["acq"])}; state = {}
    for acq in range(a.start, a.stop):
        dest = O / f"rbc_{acq:03d}.npz"
        if dest.exists():
            continue
        if time.time() - t_start > a.budget:
            break
        t0 = time.time()
        bf = beamform(src, acq, cfg, conf, grid, state)
        out = one(bf, P["phase"][row[acq]].astype(float), P["phase_ctrl"][row[acq]].astype(float)); del bf
        tmp = O / f"rbc_{acq:03d}.tmp.npz"; np.savez(tmp, acq=acq, **out); tmp.rename(dest)
        print(f"[done] acq {acq}: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
