"""CPU delay-and-sum beamforming of one 2D slice, written as a sparse matrix.

Aleph's reference beamformer (braindump ``beamform_core.beamform_iq``) needs the
GPU-only ``mach`` kernel. Because the geometry is identical for every acquisition,
the per-angle focusing operation is a fixed linear map from channel samples to
image pixels. We build it once as a sparse matrix (linear interpolation in fast
time, baseband phase rotation, f-number receive aperture) and apply it to all
frames with one sparse x dense product per angle.

STATUS: preliminary. Differences from the reference that are known:
  * one elevation plane only (default y = 0), not the 25-plane 3D volume;
  * boxcar receive apodization (reference uses a Tukey window, alpha = 0.5);
  * the sign of the baseband phase rotation is chosen by maximum coherent
    energy, not taken from the reference kernel.
Not yet validated pixel-for-pixel against the mach output.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp


@dataclass
class SliceGrid:
    x_m: np.ndarray
    z_m: np.ndarray
    y_m: float

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.z_m), len(self.x_m)

    def points(self) -> np.ndarray:
        Z, X = np.meshgrid(self.z_m, self.x_m, indexing="ij")
        return np.stack([X.ravel(), np.full(X.size, self.y_m), Z.ravel()], 1)


def make_grid(cfg: dict, slice_cfg: dict) -> SliceGrid:
    x = np.arange(slice_cfg["x_min_mm"], slice_cfg["x_max_mm"] + 1e-9, slice_cfg["dx_mm"]) * 1e-3
    z = np.arange(cfg["start_depth_m"], cfg["end_depth_m"], slice_cfg["dz_mm"] * 1e-3)
    return SliceGrid(x, z, slice_cfg["y_mm"] * 1e-3)


def array_geometry(cfg: dict, tx_delays: np.ndarray, tx_delays_elev: np.ndarray, n_cols: int, n_rows: int):
    start = (tx_delays.shape[1] - n_cols) // 2
    txd = tx_delays[:, start:start + n_cols].astype(np.float64)
    xe = (np.arange(n_cols) - (n_cols - 1) / 2) * cfg["element_pitch_x_m"]
    ye = (np.arange(n_rows) - (n_rows - 1) / 2) * cfg["element_pitch_y_m"]
    rx = np.stack([np.tile(xe, n_rows), np.repeat(ye, n_cols), np.zeros(n_rows * n_cols)], 1)
    tx_full = (txd[:, None, :] + tx_delays_elev.astype(np.float64)[:, :, None]).reshape(txd.shape[0], -1)
    return rx, tx_full


def _block(cfg, pts, rx, tx_full, n_time, sign):
    c, fs, f0, fnum = cfg["speed_of_sound_m_s"], cfg["sampling_rate_hz"], cfg["tx_freq_hz"], cfg["f_number"]
    dist = np.sqrt(((pts[:, None, :] - rx[None, :, :]) ** 2).sum(-1)) / c
    lat = np.hypot(pts[:, None, 0] - rx[None, :, 0], pts[:, None, 1] - rx[None, :, 1])
    apod = lat <= pts[:, None, 2] / (2 * fnum)
    out = []
    for a in range(tx_full.shape[0]):
        tau = np.min(tx_full[a][None, :] + dist, axis=1)[:, None] + dist
        s = (tau - cfg["rx_offset_s"]) * fs
        i0 = np.floor(s).astype(np.int64)
        w = (s - i0).astype(np.float32)
        ok = (i0 >= 0) & (i0 < n_time - 1) & apod
        ph = np.exp(sign * 1j * 2 * np.pi * f0 * tau).astype(np.complex64)
        P, R = np.nonzero(ok)
        col = R * n_time + i0[P, R]
        vals = np.concatenate([(1 - w[P, R]) * ph[P, R], w[P, R] * ph[P, R]])
        out.append(sp.csr_matrix((vals, (np.concatenate([P, P]), np.concatenate([col, col + 1]))),
                                 shape=(pts.shape[0], rx.shape[0] * n_time)))
    return out


class SliceBeamformer:
    def __init__(self, cfg: dict, grid: SliceGrid, tx_delays, tx_delays_elev, iq_shape, cache_dir=None,
                 sign: int | None = None, chunk: int = 1500):
        self.cfg, self.grid = cfg, grid
        _, n_ang, n_rows, n_cols, n_time = iq_shape
        self.n_time = n_time
        self.rx, self.tx_full = array_geometry(cfg, tx_delays, tx_delays_elev, n_cols, n_rows)
        self.sign = sign
        self.chunk = chunk
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.mats = None

    def _key(self, sign):
        h = hashlib.sha1()
        for a in (self.rx, self.tx_full, self.grid.x_m, self.grid.z_m, np.array([self.grid.y_m, sign, self.n_time])):
            h.update(np.ascontiguousarray(a).tobytes())
        return h.hexdigest()[:16]

    def build(self, sign: int):
        if self.cache_dir:
            files = [self.cache_dir / f"bf_{self._key(sign)}_a{a}.npz" for a in range(self.tx_full.shape[0])]
            if all(f.exists() for f in files):
                return [sp.load_npz(f).tocsr() for f in files]
        pts = self.grid.points()
        per_angle = [[] for _ in range(self.tx_full.shape[0])]
        for p0 in range(0, len(pts), self.chunk):
            for a, M in enumerate(_block(self.cfg, pts[p0:p0 + self.chunk], self.rx, self.tx_full, self.n_time, sign)):
                per_angle[a].append(M)
        mats = [sp.vstack(m).tocsr() for m in per_angle]
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            for f, M in zip(files, mats):
                sp.save_npz(f, M)
        return mats

    def choose_sign(self, iq_pre: np.ndarray, n_frames: int = 4, stride: int = 7) -> int:
        """Pick the baseband rotation sign that maximizes coherent energy on a sub-grid."""
        sub = SliceGrid(self.grid.x_m[::stride], self.grid.z_m[::stride], self.grid.y_m)
        energies = {}
        for sign in (+1, -1):
            mats = _block(self.cfg, sub.points(), self.rx, self.tx_full, self.n_time, sign)
            energies[sign] = float((np.abs(self._apply(mats, iq_pre[:n_frames])) ** 2).mean())
        return max(energies, key=energies.get)

    @staticmethod
    def _apply(mats, iq_pre):
        n_f = iq_pre.shape[0]
        out = None
        for a, M in enumerate(mats):
            b = M @ iq_pre[:, a].reshape(n_f, -1).T
            out = b if out is None else out + b
        return out

    def angle_matrices(self, sign: int):
        """Yield the per-angle sparse matrices one at a time (from the disk cache when present)."""
        pts = self.grid.points()
        for a in range(self.tx_full.shape[0]):
            f = self.cache_dir / f"bf_{self._key(sign)}_a{a}.npz" if self.cache_dir else None
            if f is not None and f.exists():
                yield sp.load_npz(f).tocsr()
                continue
            parts = [_block(self.cfg, pts[p0:p0 + self.chunk], self.rx, self.tx_full[a:a + 1], self.n_time, sign)[0]
                     for p0 in range(0, len(pts), self.chunk)]
            M = sp.vstack(parts).tocsr()
            del parts
            if f is not None:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                sp.save_npz(f, M)
            yield M

    def __call__(self, iq_pre: np.ndarray) -> np.ndarray:
        """iq_pre: preprocessed (frames, angles, rows, cols, time). Returns (frames, z, x) complex64."""
        if self.mats is None:
            if self.sign is None:
                self.sign = self.choose_sign(iq_pre)
            self.mats = self.build(self.sign)
        bf = self._apply(self.mats, iq_pre)  # (P, F), angles compounded
        return np.ascontiguousarray(bf.T.reshape(iq_pre.shape[0], *self.grid.shape).astype(np.complex64))
