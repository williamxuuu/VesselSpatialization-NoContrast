"""Low-memory extractor (~1.5 GB peak): reads and beamforms one transmit angle at a time.

Saves compact per-recording features (~13 MB) for the per-recording analysis:
  chan_lag1, chan_pow, chan_decorr, chan_lags, band_edges   channel-domain global motion (all angles)
  tis_dphase  (F-1, Z, X) float16   smoothed per-frame Kasai phase of the SVD tissue part (radians)
  pd_blood, bmode, svals, smooth_px

    python -I scripts/extract_features_lowmem.py configs/default.toml --start 0 --stop 216
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vsnc.beamform import SliceBeamformer, make_grid  # noqa: E402
from vsnc.features import DECORR_LAGS, depth_band_edges  # noqa: E402
from vsnc.io import UltratraceSource, load_config, preprocess_angle  # noqa: E402


def extract_one(src, acq, cfg, conf, grid, state):
    n_bands = conf["motion"]["depth_bands"]
    k_tis = conf["clutter"]["svd_tissue_components"]
    smooth = tuple(conf["motion"]["smooth_px"])
    F, n_ang, n_rows, n_cols, n_time = src.iq_shape(acq)
    edges = depth_band_edges(n_time, n_bands)
    lag1 = np.zeros((F - 1, n_bands), np.complex128)
    pw = np.zeros((F, n_bands))
    norms = np.zeros(F)
    idx = {int(L): np.arange(0, F - L, max(1, (F - L) // 40)) for L in DECORR_LAGS}
    dots = {L: np.zeros(len(i), np.complex128) for L, i in idx.items()}
    bf = None
    if state.get("bfm") is None:
        txd, txde = src.read_meta(acq)
        state["bfm"] = SliceBeamformer(cfg, grid, txd, txde, (F, n_ang, n_rows, n_cols, n_time),
                                       cache_dir=conf["output"]["cache_dir"])
    bfm = state["bfm"]
    mats = None
    for a in range(n_ang):
        x = preprocess_angle(src.read_angle(acq, a), cfg["mean_subtract_channels"])   # (F, rows, cols, T)
        p = (np.abs(x) ** 2).sum(axis=(1, 2))                                          # (F, T)
        pw += np.add.reduceat(p, edges[:-1], axis=1)
        r = (np.conj(x[:-1]) * x[1:]).sum(axis=(1, 2))                                 # (F-1, T)
        lag1 += np.add.reduceat(r, edges[:-1], axis=1)
        flat = x.reshape(F, -1)
        norms += p.sum(1)
        for L, ii in idx.items():
            dots[L] += np.einsum("ij,ij->i", np.conj(flat[ii]), flat[ii + L])
        if mats is None:
            if bfm.sign is None:
                # choose sign once from angle 0 alone (coherent energy), cached via the beamformer
                bfm.sign = _sign_from_angle(bfm, x, a)
            mats = bfm.angle_matrices(bfm.sign)
        M = next(mats)
        b = M @ x.reshape(F, -1).T                                                       # (P, F)
        bf = b if bf is None else bf + b
        del x, flat, b, M
    dec = np.array([np.mean(np.abs(dots[int(L)]) / np.sqrt(norms[idx[int(L)]] * norms[idx[int(L)] + int(L)]))
                    for L in DECORR_LAGS])
    Z, X = grid.shape
    bf = np.ascontiguousarray(bf.T.reshape(F, Z, X).astype(np.complex64))
    U, S, Vh = np.linalg.svd(bf.reshape(F, -1).T, full_matrices=False)
    tissue = ((U[:, :k_tis] * S[:k_tis]) @ Vh[:k_tis]).T.reshape(F, Z, X).astype(np.complex64)
    del U, Vh
    blood_pd = (np.abs(bf - tissue) ** 2).mean(0).astype(np.float32)
    bmode = np.abs(bf).mean(0).astype(np.float32)
    del bf
    dphase = np.empty((F - 1, Z, X), np.float16)
    for f in range(1, F):
        c = np.conj(tissue[f - 1]) * tissue[f]
        dphase[f - 1] = np.angle(uniform_filter(c.real, smooth) + 1j * uniform_filter(c.imag, smooth))
    return dict(acq=acq, bf_sign=bfm.sign, chan_lag1=lag1, chan_pow=pw, chan_decorr=dec, chan_lags=DECORR_LAGS,
                band_edges=edges, tis_dphase=dphase, smooth_px=np.array(smooth), pd_blood=blood_pd, bmode=bmode,
                svals=S.astype(np.float32))


def _sign_from_angle(bfm, x, a, stride=7):
    """Baseband rotation sign from one angle on a sub-grid (max coherent energy)."""
    from vsnc.beamform import SliceGrid, _block
    sub = SliceGrid(bfm.grid.x_m[::stride], bfm.grid.z_m[::stride], bfm.grid.y_m)
    e = {}
    for sign in (+1, -1):
        M = _block(bfm.cfg, sub.points(), bfm.rx, bfm.tx_full[a:a + 1], bfm.n_time, sign)[0]
        e[sign] = float((np.abs(M @ x[:4].reshape(4, -1).T) ** 2).mean())
    return max(e, key=e.get)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--start", type=int)
    ap.add_argument("--stop", type=int)
    a = ap.parse_args()
    conf = load_config(a.config)
    d, out = conf["data"], conf["output"]
    start = a.start if a.start is not None else d["acquisitions"]["start"]
    stop = a.stop if a.stop is not None else d["acquisitions"]["stop"]
    fdir = Path(out["features_dir"]); fdir.mkdir(parents=True, exist_ok=True)
    src = UltratraceSource(d["url"], d["user_agent"], d.get("local_cache") or None)
    cfg = src.config()
    (fdir / "acq_config.json").write_text(json.dumps(cfg, indent=1, default=float))
    grid = make_grid(cfg, conf["slice"])
    np.savez(fdir / "grid.npz", x_m=grid.x_m, z_m=grid.z_m, y_m=grid.y_m)
    state = {}
    for acq in range(start, stop):
        dest = fdir / f"acq{acq:03d}.npz"
        if dest.exists():
            print(f"[skip] acq {acq}", flush=True)
            continue
        t0 = time.time()
        feats = extract_one(src, acq, cfg, conf, grid, state)
        tmp = fdir / f"acq{acq:03d}.tmp.npz"
        np.savez(tmp, **feats)
        tmp.rename(dest)
        print(f"[done] acq {acq}: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
