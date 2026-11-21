"""Gap-free, per-recording heartbeat analysis.

Each 1.08 s recording is longer than one heartbeat (~0.8 s at 75 bpm), so every recording
contains every phase of the cardiac cycle at least once, even when it starts or ends mid-beat.
Within a recording we:

  1. integrate per-pixel tissue displacement (Kasai lag-1 phase of the SVD tissue part);
  2. slide a window exactly one heart period long across it; in each window
       - remove each pixel's linear trend,
       - take the slice-mean displacement as the *global pulse*,
       - remove the best-fit plane (bulk translation + uniform strain) -> local motion,
       - project local motion and the global pulse onto the heart rate (lock-in);
  3. express every pixel's complex amplitude *relative to that window's global pulse*.

Where the window starts only rotates every pixel and the global pulse by the same angle, so the
relative map does not depend on it. Recordings are then averaged as independent repeats; gap
lengths between recordings are never used. The only quantity shared across recordings is the
heart rate.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter

from .cardiac import remove_affine


def recording_displacement(f: dict, um_per_rad: float, smooth=(5, 5), key: str = "tis_lag1") -> np.ndarray:
    """(F, Z, X) float32 displacement in um, frame 0 = 0.

    Accepts full features (complex lag-1 products, smoothed here) or compact ones
    (``tis_dphase``: already-smoothed per-frame phase from ``extract_features_lowmem.py``).
    """
    if "tis_dphase" in f:
        dph = f["tis_dphase"].astype(np.float32)
        out = np.zeros((dph.shape[0] + 1,) + dph.shape[1:], np.float32)
        np.cumsum(dph * um_per_rad, axis=0, out=out[1:])
        return out
    lag1 = f[key]
    out = np.zeros((lag1.shape[0] + 1,) + lag1.shape[1:], np.float32)
    for i, c in enumerate(lag1):
        ph = np.angle(uniform_filter(c.real, smooth) + 1j * uniform_filter(c.imag, smooth))
        out[i + 1] = out[i] + ph * um_per_rad
    return out


def _detrend(seg: np.ndarray) -> np.ndarray:
    n = seg.shape[0]
    t = np.arange(n, dtype=np.float64) - (n - 1) / 2
    flat = seg.reshape(n, -1)
    slope = (t @ flat) / (t @ t)
    return (flat - flat.mean(0) - np.outer(t, slope)).reshape(seg.shape).astype(np.float32)


def _lockin(seg: np.ndarray, fs: float, freq: float) -> np.ndarray:
    n = seg.shape[0]
    w = np.exp(-2j * np.pi * freq * np.arange(n) / fs).astype(np.complex64)
    return (2.0 / n) * np.tensordot(w, seg, axes=([0], [0]))


def analyze_recording(d: np.ndarray, z_mm, x_mm, fs: float, fc: float, step: int = 10) -> dict:
    """Relative heartbeat maps for one recording.

    Returns
      rel1, rel2 : (Z, X) complex  local motion at fc and 2 fc, rotated so the global pulse has phase 0
                   (rel2 uses twice the global phase); amplitudes in um
      g1         : complex          global pulse amplitude at fc (mean over windows, before rotation)
      n_win      : int
    """
    T = int(round(fs / fc))
    starts = list(range(0, d.shape[0] - T + 1, step)) or [0]
    rel1 = rel2 = 0
    g_abs = 0.0
    for s in starts:
        seg = _detrend(d[s:s + T])
        g = seg.reshape(T, -1).mean(1)                       # global pulse (bulk)
        G1 = _lockin(g[:, None], fs, fc)[0]
        loc = remove_affine(seg, z_mm, x_mm)
        A1, A2 = _lockin(loc, fs, fc), _lockin(loc, fs, 2 * fc)
        u = np.conj(G1) / max(abs(G1), 1e-12)
        rel1 = rel1 + A1 * u
        rel2 = rel2 + A2 * u ** 2
        g_abs += abs(G1)
    n = len(starts)
    return dict(rel1=rel1 / n, rel2=rel2 / n, g_abs=g_abs / n, n_win=n)


def global_fit_r2(d: np.ndarray, fs: float, fc: float) -> float:
    """R^2 of (linear trend + fc + 2fc sinusoids) fitted to the slice-mean displacement of one recording."""
    g = d.reshape(d.shape[0], -1).mean(1).astype(np.float64)
    t = np.arange(len(g)) / fs
    X = np.column_stack([np.ones_like(t), t] + [f(2 * np.pi * h * fc * t) for h in (1, 2) for f in (np.cos, np.sin)])
    beta, *_ = np.linalg.lstsq(X, g, rcond=None)
    X0 = X[:, :2]
    b0, *_ = np.linalg.lstsq(X0, g, rcond=None)
    ss_full = np.sum((g - X @ beta) ** 2)
    ss_trend = np.sum((g - X0 @ b0) ** 2)
    return float(1 - ss_full / ss_trend)


def combine(rels: np.ndarray) -> dict:
    """rels: (K, Z, X) complex relative maps from K recordings -> mean and repeatability.

    repeatability z = |mean| / (spread / sqrt(K)): how many standard errors the average sits
    from zero. A pixel that pulses the same way in every recording has a large z.
    """
    K = rels.shape[0]
    m = rels.mean(0)
    spread = np.sqrt(np.mean(np.abs(rels - m) ** 2, 0))
    return dict(mean=m, z=np.abs(m) / (spread / np.sqrt(K) + 1e-12))


def random_rotation_null(rels: np.ndarray, stat, n_perm: int = 200, seed: int = 0) -> np.ndarray:
    """Null distribution of ``stat(mean_map)`` when each recording's map is rotated by a random angle.

    This keeps every recording's spatial pattern but breaks its lock to the global pulse, so it
    tests whether the *pulse-locked* agreement across recordings is more than chance.
    """
    rng = np.random.default_rng(seed)
    K = rels.shape[0]
    out = []
    for _ in range(n_perm):
        rot = np.exp(1j * rng.uniform(0, 2 * np.pi, K)).astype(np.complex64)
        out.append(stat((rels * rot[:, None, None]).mean(0)))
    return np.array(out)
