"""GPU delay-and-sum beamforming of the full 3D volume (PyTorch; CUDA, or CPU for testing).

Same geometry and conventions as ``vsnc.beamform`` (receive positions, per-angle transmit delays, linear interpolation
in fast time, baseband phase rotation, f-number receive aperture, angle compounding), evaluated on a 3D grid of
elevation planes x depth x lateral. For y = 0 the output equals ``SliceBeamformer`` (checked in
``scripts/check_beamform3d.py``).

Implementation: for a chunk of voxels and one transmit angle, the two fast-time samples that bracket each
voxel-to-element delay are gathered for all frames at once, (voxels, elements, frames), and contracted with the
interpolation weights x phase x aperture coefficients. Memory per chunk is set by ``chunk_bytes``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .beamform import array_geometry


@dataclass
class VolumeGrid:
    x_m: np.ndarray
    y_m: np.ndarray
    z_m: np.ndarray

    @property
    def shape(self) -> tuple[int, int, int]:
        return len(self.y_m), len(self.z_m), len(self.x_m)

    def points(self) -> np.ndarray:
        Y, Z, X = np.meshgrid(self.y_m, self.z_m, self.x_m, indexing="ij")
        return np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)


def make_volume_grid(cfg: dict, g: dict) -> VolumeGrid:
    x = np.arange(g["x_min_mm"], g["x_max_mm"] + 1e-9, g["dx_mm"]) * 1e-3
    y = np.linspace(g["y_min_mm"], g["y_max_mm"], int(g["n_y"])) * 1e-3
    z0 = g.get("z_min_mm", cfg["start_depth_m"] * 1e3) * 1e-3
    z1 = g.get("z_max_mm", cfg["end_depth_m"] * 1e3) * 1e-3
    z = np.arange(z0, z1, g["dz_mm"] * 1e-3)
    return VolumeGrid(x, y, z)


class VolumeBeamformer:
    def __init__(self, cfg: dict, grid: VolumeGrid, tx_delays, tx_delays_elev, iq_shape, device="cuda",
                 sign: int | None = 1, chunk_bytes: float = 2e9):
        self.cfg, self.grid, self.device = cfg, grid, torch.device(device)
        n_frames, n_ang, n_rows, n_cols, n_time = iq_shape
        rx, tx_full = array_geometry(cfg, tx_delays, tx_delays_elev, n_cols, n_rows)
        self.n_time, self.n_frames, self.n_rx = n_time, n_frames, rx.shape[0]
        self.rx = torch.as_tensor(rx, dtype=torch.float64, device=self.device)
        self.tx = torch.as_tensor(tx_full, dtype=torch.float64, device=self.device)
        self.pts = torch.as_tensor(grid.points(), dtype=torch.float64, device=self.device)
        self.sign = sign
        # two gathered (chunk, n_rx, n_frames) complex64 tensors dominate memory
        self.chunk = max(8, int(chunk_bytes // (self.n_rx * n_frames * 8 * 2)))

    def _coeffs(self, pts: torch.Tensor, a: int, sign: int):
        c, fs, f0, fnum = (self.cfg[k] for k in ("speed_of_sound_m_s", "sampling_rate_hz", "tx_freq_hz", "f_number"))
        dist = torch.cdist(pts, self.rx) / c                                        # (n, R) s
        lat = torch.hypot(pts[:, None, 0] - self.rx[None, :, 0], pts[:, None, 1] - self.rx[None, :, 1])
        apod = lat <= pts[:, None, 2] / (2 * fnum)
        tau = torch.min(self.tx[a][None, :] + dist, dim=1).values[:, None] + dist  # (n, R)
        s = (tau - self.cfg["rx_offset_s"]) * fs
        i0 = torch.floor(s)
        w = (s - i0).to(torch.float32)
        i0 = i0.to(torch.int64)
        ok = ((i0 >= 0) & (i0 < self.n_time - 1) & apod).to(torch.float32)
        ph = torch.polar(torch.ones_like(tau), sign * 2 * np.pi * f0 * tau).to(torch.complex64)
        idx = torch.arange(self.n_rx, device=self.device)[None, :] * self.n_time + i0.clamp(0, self.n_time - 2)
        return idx, ((1 - w) * ok) * ph, (w * ok) * ph

    def add_angle(self, out: torch.Tensor | None, a: int, x: np.ndarray, sign: int | None = None,
                  pts: torch.Tensor | None = None) -> torch.Tensor:
        """Accumulate one transmit angle. x: preprocessed (frames, rows, cols, time) for angle a. Returns (voxels, frames)."""
        sign = self.sign if sign is None else sign
        pts = self.pts if pts is None else pts
        D = torch.as_tensor(np.ascontiguousarray(x.reshape(x.shape[0], -1).T), device=self.device)  # (R*T, F)
        if out is None:
            out = torch.zeros((pts.shape[0], x.shape[0]), dtype=torch.complex64, device=self.device)
        for p0 in range(0, pts.shape[0], self.chunk):
            p1 = min(p0 + self.chunk, pts.shape[0])
            idx, c0, c1 = self._coeffs(pts[p0:p1], a, sign)
            out[p0:p1] += torch.einsum("nr,nrf->nf", c0, D[idx]) + torch.einsum("nr,nrf->nf", c1, D[idx + 1])
        del D
        return out

    def choose_sign(self, x_angle0: np.ndarray, n_frames: int = 4, stride: int = 7) -> int:
        """Baseband rotation sign with the larger coherent energy on a coarse sub-grid of the central plane."""
        g = self.grid
        yc = g.y_m[np.argmin(np.abs(g.y_m))]
        Z, X = np.meshgrid(g.z_m[::stride], g.x_m[::stride], indexing="ij")
        pts = torch.as_tensor(np.stack([X.ravel(), np.full(X.size, yc), Z.ravel()], 1), dtype=torch.float64, device=self.device)
        e = {s: float((self.add_angle(None, 0, x_angle0[:n_frames], sign=s, pts=pts).abs() ** 2).mean()) for s in (1, -1)}
        return max(e, key=e.get)
