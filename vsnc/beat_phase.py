"""Cardiac phase for every frame without an ECG ("retrospective self-gating").

1. Beats = sharp drops in the whole-slice (channel-domain, deep bands) displacement, the fast systolic
   phase of the pulse; detected per recording.
2. Recordings are placed on one clock with a fixed dead time between them (default 50 ms: the median
   gap implied by the within-recording beat interval, consistent with the decorrelation estimates).
3. The beat sequence is cleaned: beats closer than 0.55 T are merged (keep the stronger), and gaps longer
   than 1.5 T are filled with evenly spaced inferred beats (T = running median interval).
4. Phase in [0, 1) between consecutive beats: phi = (t - t_k) / (t_{k+1} - t_k).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks


def deep_velocity(chan_lag1: np.ndarray, um_per_rad: float, fs: float, bands=slice(2, None)) -> np.ndarray:
    """chan_lag1: (K, F-1, B) -> (K, F-1) whole-slice velocity in um/s."""
    return np.angle(chan_lag1[:, :, bands].sum(2)) * um_per_rad * fs


def detect_drops(v: np.ndarray, fs: float, k_mad: float = 2.5, smooth: int = 9):
    s = np.convolve(-v, np.ones(smooth) / smooth, "same")
    med = np.median(s); mad = np.median(np.abs(s - med)) * 1.4826
    pk, prop = find_peaks(s, distance=int(0.45 * fs), height=med + k_mad * mad, prominence=k_mad * mad)
    return pk + 1, prop["peak_heights"]


def gated_phase(v_all: np.ndarray, fs: float, gap_s: float = 0.05, k_mad: float = 2.5):
    K, Fm1 = v_all.shape
    F = Fm1 + 1
    starts = np.arange(K) * (F / fs + gap_s)
    times, strength, rec = [], [], []
    for k in range(K):
        pk, h = detect_drops(v_all[k], fs, k_mad)
        times += list(starts[k] + pk / fs); strength += list(h); rec += [k] * len(pk)
    times, strength, rec = map(np.array, (times, strength, rec))
    o = np.argsort(times); times, strength, rec = times[o], strength[o], rec[o]
    T = np.median(np.diff(times)[np.diff(times) < 1.3 * np.median(np.diff(times))])
    # merge beats that are too close (keep the stronger)
    keep = np.ones(len(times), bool)
    for i in range(1, len(times)):
        j = i - 1
        while j >= 0 and not keep[j]:
            j -= 1
        if j >= 0 and times[i] - times[j] < 0.55 * T:
            if strength[i] > strength[j]:
                keep[j] = False
            else:
                keep[i] = False
    t_det = times[keep]
    # fill missed beats
    full, inferred = [t_det[0]], [False]
    for a, b in zip(t_det[:-1], t_det[1:]):
        n = int(round((b - a) / T))
        if n >= 2 and (b - a) > 1.5 * T:
            for m in range(1, n):
                full.append(a + m * (b - a) / n); inferred.append(True)
        full.append(b); inferred.append(False)
    full, inferred = np.array(full), np.array(inferred)
    # phase per frame
    t_frames = starts[:, None] + np.arange(F)[None, :] / fs
    idx = np.searchsorted(full, t_frames, side="right") - 1
    valid = (idx >= 0) & (idx < len(full) - 1)
    idx_c = np.clip(idx, 0, len(full) - 2)
    phi = (t_frames - full[idx_c]) / (full[idx_c + 1] - full[idx_c])
    phi[~valid] = np.nan
    return dict(phase=phi.astype(np.float32), beats=full, inferred=inferred, detected=t_det, T=float(T),
                starts=starts, n_detected=int(keep.sum()), n_inferred=int(inferred.sum()))
