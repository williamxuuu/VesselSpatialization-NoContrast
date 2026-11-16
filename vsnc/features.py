"""Per-acquisition feature extraction (everything later stages need, so raw IQ can be discarded).

Saved per acquisition (``acqNNN.npz``):
  chan_lag1    (F-1, B) complex  lag-1 autocorrelation of channel data per depth band (all angles/rows/channels)
  chan_pow     (F, B)   float    channel power per depth band
  chan_decorr  (L,)     float    mean |rho(lag)| of whole channel frames, for lags in ``DECORR_LAGS``
  chan_first/last       complex  first and last preprocessed channel frames (for cross-boundary measures)
  tis_lag1     (F-1, Z, X) complex  lag-1 autocorrelation of the *tissue* (low-rank SVD) part of the slice
  tis_first/last (Z, X) complex     first / last tissue frames of the slice
  pd_blood     (Z, X)   float    mean power of the SVD-filtered (blood + bubble) part: the ULM-style signal
  bmode        (Z, X)   float    mean magnitude of the beamformed slice
  svals        (F,)     float    singular values of the slice Casorati matrix
"""
from __future__ import annotations

import numpy as np

DECORR_LAGS = np.array([1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 60, 80, 120])


def depth_band_edges(n_samples: int, n_bands: int) -> np.ndarray:
    return np.linspace(0, n_samples, n_bands + 1).astype(int)


def channel_features(x: np.ndarray, n_bands: int) -> dict:
    """x: preprocessed (F, angles, rows, cols, samples) complex64."""
    F = x.shape[0]
    edges = depth_band_edges(x.shape[-1], n_bands)
    lag1 = np.empty((F - 1, n_bands), np.complex128)
    pw = np.empty((F, n_bands))
    flat = x.reshape(F, -1)
    norms = np.einsum("ij,ij->i", flat.real, flat.real) + np.einsum("ij,ij->i", flat.imag, flat.imag)
    for f in range(F):
        p = (np.abs(x[f]) ** 2).sum(axis=(0, 1, 2))
        pw[f] = np.add.reduceat(p, edges[:-1])
        if f:
            r = (np.conj(x[f - 1]) * x[f]).sum(axis=(0, 1, 2))
            lag1[f - 1] = np.add.reduceat(r, edges[:-1])
    dec = []
    for L in DECORR_LAGS:
        idx = np.arange(0, F - L, max(1, (F - L) // 40))
        vals = [abs(np.vdot(flat[i], flat[i + L])) / np.sqrt(norms[i] * norms[i + L]) for i in idx]
        dec.append(np.mean(vals))
    return dict(chan_lag1=lag1, chan_pow=pw, chan_decorr=np.array(dec), chan_lags=DECORR_LAGS,
                chan_first=x[0].copy(), chan_last=x[-1].copy(), band_edges=edges)


def slice_features(bf: np.ndarray, k_tissue: int) -> dict:
    """bf: (F, Z, X) complex64 beamformed slice."""
    F, Z, X = bf.shape
    cas = bf.reshape(F, -1).T                        # (P, F)
    U, S, Vh = np.linalg.svd(cas, full_matrices=False)
    tissue = ((U[:, :k_tissue] * S[:k_tissue]) @ Vh[:k_tissue]).T.reshape(F, Z, X).astype(np.complex64)
    blood = bf - tissue
    return dict(
        tis_lag1=(np.conj(tissue[:-1]) * tissue[1:]).astype(np.complex64),
        tis_first=tissue[0], tis_last=tissue[-1],
        pd_blood=(np.abs(blood) ** 2).mean(0).astype(np.float32),
        bmode=np.abs(bf).mean(0).astype(np.float32),
        svals=S.astype(np.float32),
    )


def tissue_sweep(bf: np.ndarray, cutoffs) -> dict:
    """Tissue-part features for several SVD cutoffs from one decomposition (for leakage tests)."""
    F, Z, X = bf.shape
    U, S, Vh = np.linalg.svd(bf.reshape(F, -1).T, full_matrices=False)
    out = {}
    for k in cutoffs:
        t = ((U[:, :k] * S[:k]) @ Vh[:k]).T.reshape(F, Z, X).astype(np.complex64)
        out[f"tis_lag1_k{k}"] = (np.conj(t[:-1]) * t[1:]).astype(np.complex64)
        out[f"tis_first_k{k}"] = t[0]
        out[f"tis_last_k{k}"] = t[-1]
    return out
