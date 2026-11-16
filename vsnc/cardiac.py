"""Heart-rate detection and heartbeat-locked (cardiac-gated) per-pixel features, with no ECG.

The cardiac reference is taken from the data itself: the dominant spectral peak of the
global tissue-displacement trace in a physiological band.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt, welch


def highpass(x: np.ndarray, fs: float, fc: float = 0.4, axis: int = 0) -> np.ndarray:
    sos = butter(2, fc, btype="high", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=axis)


def psd(x: np.ndarray, fs: float, seg_s: float = 8.0):
    f, p = welch(x, fs=fs, nperseg=int(seg_s * fs), detrend="linear", axis=0)
    return f, p


def heart_rate(f: np.ndarray, p: np.ndarray, band=(0.6, 2.5)) -> dict:
    """Peak in ``band`` plus a peak-to-floor ratio (floor = median power in the band)."""
    m = (f >= band[0]) & (f <= band[1])
    i = np.argmax(p[m])
    fc = float(f[m][i])
    return dict(f_hz=fc, bpm=60 * fc, peak_to_median=float(p[m][i] / np.median(p[m])))


def project(x: np.ndarray, fs: float, freq: float, axis: int = 0) -> np.ndarray:
    """Complex amplitude of ``x`` at ``freq``:  A e^{i phi} = (2/N) sum_t x(t) e^{-i 2 pi f t}."""
    n = x.shape[axis]
    t = np.arange(n) / fs
    w = np.exp(-2j * np.pi * freq * t).astype(np.complex64)
    return (2.0 / n) * np.tensordot(w, x, axes=([0], [axis]))


def fold(x: np.ndarray, fs: float, period_s: float, n_bins: int = 40):
    """Average a 1-D (or (T, B)) signal over cardiac phase (assumes a steady heart rate)."""
    t = np.arange(x.shape[0]) / fs
    ph = (t % period_s) / period_s
    b = np.minimum((ph * n_bins).astype(int), n_bins - 1)
    mean = np.stack([x[b == i].mean(0) for i in range(n_bins)])
    sd = np.stack([x[b == i].std(0) for i in range(n_bins)])
    return (np.arange(n_bins) + 0.5) / n_bins, mean, sd


def remove_affine(d: np.ndarray, z: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Per time point, subtract the best-fit plane a + b z + c x over the slice.

    Removes bulk (probe/head) translation and uniform linear strain so what remains is
    *local* motion that differs from its surroundings.
    """
    Z, X = np.meshgrid(z, x, indexing="ij")
    A = np.stack([np.ones(Z.size), Z.ravel(), X.ravel()], 1)
    pinv = np.linalg.pinv(A)                       # (3, P)
    flat = d.reshape(d.shape[0], -1)               # (T, P)
    coef = flat @ pinv.T                           # (T, 3)
    return (flat - coef @ A.T).reshape(d.shape).astype(np.float32)


def detect_beats(v: np.ndarray, fs: float, min_ibi_s: float = 0.45, k_mad: float = 3.0):
    """Sharp positive velocity transients (systolic upstrokes) in a 1-D velocity trace."""
    from scipy.signal import find_peaks
    med = np.median(v)
    mad = np.median(np.abs(v - med)) * 1.4826
    pk, _ = find_peaks(v, distance=int(min_ibi_s * fs), prominence=k_mad * mad)
    return pk
