"""Heartbeat-locked blood (bubble) signal per pixel -> arteries vs veins by pulsatility.

For every recording: beamform the slice (one angle at a time, ~1.5 GB peak), split tissue/blood by SVD,
then lock the per-frame blood signal to the ECG-free cardiac phase (work/beat_phase.npz, from scripts/cardiac_phase.py).
Only small per-pixel maps are saved (~4 MB per recording), not frames.

Quantities (each saved as mean, 1st and 2nd harmonic for the heartbeat, and the same for the 0.6 s control rhythm):
  p24    blood power, SVD tissue cutoff 24
  p48    blood power, stricter cutoff 48 (checks that tissue leakage is not driving the pulsation)
  pfast  blood power restricted to Doppler shifts > 15 Hz (bubbles moving > ~6 mm/s axially; tissue cannot leak here)
  vel    axial blood velocity from lag-1 phase (mm/s; can alias above ~4 cm/s at this frame rate)

    python -I scripts/extract_blood.py configs/default.toml --phase work/beat_phase.npz --out work/blood
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_features_lowmem import _sign_from_angle  # noqa: E402
from vsnc.beamform import SliceBeamformer, make_grid  # noqa: E402
from vsnc.io import UltratraceSource, load_config, preprocess_angle  # noqa: E402

FAST_HZ = 15.0


def beamform(src, acq, cfg, conf, grid, state):
    F, n_ang, n_rows, n_cols, n_time = src.iq_shape(acq)
    if state.get("bfm") is None:
        txd, txde = src.read_meta(acq)
        state["bfm"] = SliceBeamformer(cfg, grid, txd, txde, (F, n_ang, n_rows, n_cols, n_time),
                                       cache_dir=conf["output"]["cache_dir"])
    bfm = state["bfm"]; mats = None; bf = None
    for a in range(n_ang):
        x = preprocess_angle(src.read_angle(acq, a), cfg["mean_subtract_channels"])
        if mats is None:
            if bfm.sign is None:
                bfm.sign = _sign_from_angle(bfm, x, a)
            mats = bfm.angle_matrices(bfm.sign)
        b = next(mats) @ x.reshape(F, -1).T
        bf = b if bf is None else bf + b
        del x, b
    Z, X = grid.shape
    return np.ascontiguousarray(bf.T.reshape(F, Z, X).astype(np.complex64))


def lock(q, ph, prefix, out):
    """mean and heartbeat-locked harmonics of a per-frame map stack q (n, Z, X) at phases ph (n,)."""
    ok = np.isfinite(ph); n = int(ok.sum())
    qv = q[ok]
    out[f"{prefix}_mean"] = qv.mean(0).astype(np.float32)
    for h in (1, 2):
        w = np.exp(-2j * np.pi * h * ph[ok]).astype(np.complex64)
        out[f"{prefix}_h{h}"] = ((2.0 / max(n, 1)) * np.tensordot(w, qv, axes=([0], [0]))).astype(np.complex64)
    out[f"{prefix}_n"] = n


def blood_one(bf, fs, um_per_rad, ph_beat, ph_ctrl):
    F, Z, X = bf.shape
    U, S, Vh = np.linalg.svd(bf.reshape(F, -1).T, full_matrices=False)
    flat = bf.reshape(F, -1).T
    b24 = (flat - (U[:, :24] * S[:24]) @ Vh[:24]).T.reshape(F, Z, X)
    b48 = (flat - (U[:, :48] * S[:48]) @ Vh[:48]).T.reshape(F, Z, X)
    del U, Vh, flat
    spec = np.fft.fft(b24, axis=0); f = np.fft.fftfreq(F, 1 / fs)
    spec[np.abs(f) < FAST_HZ] = 0
    bfast = np.fft.ifft(spec, axis=0).astype(np.complex64); del spec
    sm = lambda a: uniform_filter(a, (0, 3, 3))
    q = {"p24": sm(np.abs(b24) ** 2), "p48": sm(np.abs(b48) ** 2), "pfast": sm(np.abs(bfast) ** 2)}
    r = np.conj(b24[:-1]) * b24[1:]
    r = uniform_filter(r.real, (0, 5, 5)) + 1j * uniform_filter(r.imag, (0, 5, 5))
    vel = (np.angle(r) * um_per_rad * fs * 1e-3).astype(np.float32)          # mm/s, + = phase advancing
    out = {"svals": S.astype(np.float32), "r_mean": r.mean(0).astype(np.complex64)}
    for name, ph in (("beat", ph_beat), ("ctrl", ph_ctrl)):
        for k, v in q.items():
            lock(v, ph, f"{name}_{k}", out)
        lock(vel, ph[1:], f"{name}_vel", out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("--phase", required=True); ap.add_argument("--out", default="work/blood")
    ap.add_argument("--start", type=int, default=0); ap.add_argument("--stop", type=int, default=216); ap.add_argument("--step", type=int, default=1)
    a = ap.parse_args()
    conf = load_config(a.config); d = conf["data"]
    O = Path(a.out); O.mkdir(parents=True, exist_ok=True)
    src = UltratraceSource(d["url"], d["user_agent"], d.get("local_cache") or None)
    cfg = src.config(); grid = make_grid(cfg, conf["slice"])
    fs = float(cfg["frame_rate_hz"]) if "frame_rate_hz" in cfg else float(cfg["frame_rate"])
    um_per_rad = cfg["speed_of_sound_m_s"] / (4 * np.pi * cfg["tx_freq_hz"]) * 1e6
    P = np.load(a.phase); row = {int(v): i for i, v in enumerate(P["acq"])}
    state = {}
    for acq in range(a.start, a.stop, a.step):
        dest = O / f"blood_{acq:03d}.npz"
        if dest.exists():
            print(f"[skip] acq {acq}", flush=True); continue
        t0 = time.time()
        bf = beamform(src, acq, cfg, conf, grid, state)
        i = row[acq]
        out = blood_one(bf, fs, um_per_rad, P["phase"][i].astype(np.float64), P["phase_ctrl"][i].astype(np.float64))
        del bf
        tmp = O / f"blood_{acq:03d}.tmp.npz"; np.savez(tmp, acq=acq, fs=fs, **out); tmp.rename(dest)
        print(f"[done] acq {acq}: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
