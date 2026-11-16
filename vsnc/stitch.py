"""Join per-acquisition features into one gap-aware timeline.

Consecutive acquisitions are *nearly* contiguous: the last frame of acquisition k and
the first frame of k+1 are separated by a few extra frames of dead time. We estimate
that separation from how decorrelated the two frames are, compared with the
decorrelation-vs-lag curve measured inside the neighbouring acquisitions, then place
every frame on a common clock and linearly interpolate across the small gaps.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter


def load_features(features_dir: str | Path, acq_ids=None) -> list[dict]:
    files = sorted(Path(features_dir).glob("acq[0-9][0-9][0-9].npz"))
    out = []
    for f in files:
        acq = int(f.stem[3:])
        if acq_ids is not None and acq not in acq_ids:
            continue
        z = np.load(f)
        out.append({k: z[k] for k in z.files})
    return out


def frame_rho(a: np.ndarray, b: np.ndarray) -> complex:
    a, b = a.ravel().astype(np.complex128), b.ravel().astype(np.complex128)
    return np.vdot(a, b) / np.sqrt(np.vdot(a, a).real * np.vdot(b, b).real)


def boundary_separation(prev: dict, nxt: dict) -> dict:
    """Estimated separation (in frames) between prev's last and nxt's first frame."""
    rho_b = abs(frame_rho(prev["chan_last"], nxt["chan_first"]))
    lags = prev["chan_lags"].astype(float)
    curve = np.minimum(0.5 * (prev["chan_decorr"] + nxt["chan_decorr"]), 1.0)
    dec = np.clip(1 - curve, 1e-9, None)
    # decorrelation grows monotonically with lag; interpolate in log-log
    order = np.argsort(dec)
    L = float(np.exp(np.interp(np.log(max(1 - rho_b, 1e-9)), np.log(dec[order]), np.log(lags[order]))))
    return dict(rho=rho_b, lag_frames=max(L, 1.0))


def _band_sums(prod: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.add.reduceat(prod.sum(axis=(0, 1, 2)), edges[:-1])


def global_displacement(feats: list[dict], um_per_rad: float, gap_mode: str = "capped",
                        cap_frames: float = 23.0, fixed_frames: float | None = None):
    """Channel-domain displacement per depth band on the gap-aware frame clock.

    gap_mode: "estimated" uses each join's decorrelation estimate as is; "capped" limits it to
    ``cap_frames`` (large estimates usually mean the join fell on fast motion, not a long pause);
    "fixed" uses ``fixed_frames`` for every join.
    Returns (frame_index, disp_um[N, B], boundaries) where frame_index is the integer
    position of every measured frame on a uniform clock (gaps leave missing indices).
    """
    idx, disp, bounds = [0], [np.zeros(feats[0]["chan_lag1"].shape[1])], []
    pos = 0
    for k, f in enumerate(feats):
        if k:
            sep = boundary_separation(feats[k - 1], f)
            used = {"estimated": sep["lag_frames"], "capped": min(sep["lag_frames"], cap_frames),
                    "fixed": fixed_frames}[gap_mode]
            sep["used_frames"] = float(used)
            step = np.angle(_band_sums(np.conj(feats[k - 1]["chan_last"]) * f["chan_first"], f["band_edges"]))
            pos += max(1, int(round(used)))
            idx.append(pos)
            disp.append(disp[-1] + step * um_per_rad)
            bounds.append(dict(after_acq=int(feats[k - 1]["acq"]), **sep, missing_frames=max(1, int(round(sep["used_frames"]))) - 1))
        for ph in np.angle(f["chan_lag1"]):
            pos += 1
            idx.append(pos)
            disp.append(disp[-1] + ph * um_per_rad)
    return np.array(idx), np.array(disp), bounds


def pixel_displacement(feats: list[dict], frame_index: np.ndarray, um_per_rad: float, smooth=(5, 5)):
    """Per-pixel tissue displacement (um) on the same clock as ``global_displacement``.

    Uses the lag-1 autocorrelation of the low-rank (tissue) part of the slice, box-smoothed
    over ``smooth`` pixels before taking the phase (Kasai estimator).
    """
    def sm(c):
        return uniform_filter(c.real, smooth) + 1j * uniform_filter(c.imag, smooth)

    Z, X = feats[0]["tis_first"].shape
    out = np.zeros((len(frame_index), Z, X), np.float32)
    n = 1
    for k, f in enumerate(feats):
        if k:
            out[n] = out[n - 1] + np.angle(sm(np.conj(feats[k - 1]["tis_last"]) * f["tis_first"])) * um_per_rad
            n += 1
        for c in f["tis_lag1"]:
            out[n] = out[n - 1] + np.angle(sm(c)) * um_per_rad
            n += 1
    assert n == len(frame_index)
    return out


def to_uniform(frame_index: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Place samples at integer frame positions and linearly interpolate the gaps (axis 0)."""
    n = frame_index[-1] + 1
    out = np.empty((n,) + values.shape[1:], values.dtype)
    out[frame_index] = values
    missing = np.setdiff1d(np.arange(n), frame_index)
    if missing.size:
        # each gap is bracketed by measured samples
        lo = frame_index[np.searchsorted(frame_index, missing) - 1]
        hi = frame_index[np.searchsorted(frame_index, missing)]
        w = ((missing - lo) / (hi - lo)).reshape((-1,) + (1,) * (values.ndim - 1))
        out[missing] = (1 - w) * out[lo] + w * out[hi]
    return out
