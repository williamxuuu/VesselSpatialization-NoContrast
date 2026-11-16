"""Reading Aleph's neutral ultratrace: remote (HTTP range requests) or from a local cache.

The sample file is one ~103 GB HDF5 with 216 acquisitions. Each acquisition stores
``iq_frames`` with shape (frames=240, angles=4, rows=8, channels=134, samples=120),
complex64, gzip-compressed (~475 MB each on the wire). Reading one acquisition does
not require downloading the whole file.
"""
from __future__ import annotations

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def load_config(path: str | Path) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


@dataclass
class Acquisition:
    acq_id: int
    iq: np.ndarray          # (frames, angles, rows, channels, samples) complex64
    tx_delays: np.ndarray   # (angles, 140)
    tx_delays_elev: np.ndarray  # (angles, rows)


class UltratraceSource:
    """Lazy reader. Uses ``local_cache`` files when present, otherwise the remote HDF5."""

    def __init__(self, url: str, user_agent: str = "ultratrace-ulm", local_cache: str | None = None):
        self.url = url
        self.user_agent = user_agent
        self.local_cache = Path(local_cache) if local_cache else None
        self._h5 = None

    def _remote(self):
        if self._h5 is None:
            import fsspec
            import h5py

            fs = fsspec.filesystem("http", headers={"User-Agent": self.user_agent})
            fobj = fs.open(self.url, "rb", cache_type="readahead", block_size=32 * 2**20)
            self._h5 = h5py.File(fobj, "r")
        return self._h5

    def config(self) -> dict:
        if self.local_cache and (self.local_cache / "config.npy").exists():
            return np.load(self.local_cache / "config.npy", allow_pickle=True).item()
        return {k: (v.item() if hasattr(v, "item") else v) for k, v in self._remote()["config"].attrs.items()}

    def cached(self, acq_id: int) -> bool:
        return bool(self.local_cache) and (self.local_cache / f"acq{acq_id}_iq.npy").exists()

    def read(self, acq_id: int) -> Acquisition:
        if self.cached(acq_id):
            c = self.local_cache
            return Acquisition(
                acq_id,
                np.load(c / f"acq{acq_id}_iq.npy"),
                np.load(c / f"acq{acq_id}_txd.npy"),
                np.load(c / f"acq{acq_id}_txde.npy"),
            )
        g = self._remote()[f"acquisitions/{acq_id}"]
        return Acquisition(acq_id, g["iq_frames"][()], g["tx_delays"][()], g["tx_delays_elev"][()])

    def read_meta(self, acq_id: int):
        """Transmit delays only (small)."""
        if self.cached(acq_id):
            c = self.local_cache
            return np.load(c / f"acq{acq_id}_txd.npy"), np.load(c / f"acq{acq_id}_txde.npy")
        g = self._remote()[f"acquisitions/{acq_id}"]
        return g["tx_delays"][()], g["tx_delays_elev"][()]

    def iq_shape(self, acq_id: int) -> tuple:
        if self.cached(acq_id):
            return np.load(self.local_cache / f"acq{acq_id}_iq.npy", mmap_mode="r").shape
        return self._remote()[f"acquisitions/{acq_id}/iq_frames"].shape

    def read_angle(self, acq_id: int, angle: int) -> np.ndarray:
        """One transmit angle of one acquisition: (frames, rows, channels, samples) complex64 (~250 MB)."""
        if self.cached(acq_id):
            return np.array(np.load(self.local_cache / f"acq{acq_id}_iq.npy", mmap_mode="r")[:, angle])
        return self._remote()[f"acquisitions/{acq_id}/iq_frames"][:, angle]

    def drop_cache(self, acq_id: int) -> None:
        if not self.local_cache:
            return
        for suffix in ("iq", "txd", "txde"):
            p = self.local_cache / f"acq{acq_id}_{suffix}.npy"
            if p.exists():
                p.unlink()


def preprocess_angle(iq_a: np.ndarray, mean_subtract_channels: bool = True) -> np.ndarray:
    """``preprocess`` for one angle: (frames, rows, channels, samples) -> same shape."""
    x = np.flip(np.asarray(iq_a, dtype=np.complex64), axis=2)
    if mean_subtract_channels:
        x = x - x.mean(axis=2, keepdims=True)
    return np.ascontiguousarray(x)


def preprocess(iq: np.ndarray, mean_subtract_channels: bool = True) -> np.ndarray:
    """Mirror of braindump's numpy preprocess for this sample (saturation on, no noise loops).

    Flips the channel axis (tx delays and IQ are stored mirrored) and removes the
    across-channel mean per sample, as the reference config requests.
    """
    x = np.flip(np.asarray(iq, dtype=np.complex64), axis=3)
    if mean_subtract_channels:
        x = x - x.mean(axis=3, keepdims=True)
    return np.ascontiguousarray(x)
