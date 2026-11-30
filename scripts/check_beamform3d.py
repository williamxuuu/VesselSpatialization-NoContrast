"""Check the 3D beamformer against the plane beamformer on the y = 0 plane (coarse grid, a few frames).

    python -I scripts/check_beamform3d.py configs/default.toml --acq 0 [--device cuda]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vsnc.beamform import SliceBeamformer, SliceGrid  # noqa: E402
from vsnc.beamform3d import VolumeBeamformer, VolumeGrid  # noqa: E402
from vsnc.io import UltratraceSource, load_config, preprocess_angle  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("--acq", type=int, default=0); ap.add_argument("--device", default="cpu")
    ap.add_argument("--frames", type=int, default=6)
    a = ap.parse_args()
    conf = load_config(a.config); d = conf["data"]
    src = UltratraceSource(d["url"], d["user_agent"], d.get("local_cache") or None)
    cfg = src.config(); txd, txde = src.read_meta(a.acq); shape = src.iq_shape(a.acq)
    x = np.arange(-20, 20.01, 1.0) * 1e-3; z = np.arange(cfg["start_depth_m"], cfg["end_depth_m"], 1e-3)
    xs = [preprocess_angle(src.read_angle(a.acq, k), cfg["mean_subtract_channels"])[:a.frames] for k in range(shape[1])]
    shape_f = (a.frames,) + tuple(shape[1:])

    t = time.time()
    sb = SliceBeamformer(cfg, SliceGrid(x, z, 0.0), txd, txde, shape_f, sign=1)
    ref = sb(np.stack(xs, 1))                                                     # (F, Z, X)
    t_ref = time.time() - t
    t = time.time()
    vb = VolumeBeamformer(cfg, VolumeGrid(x, np.array([0.0]), z), txd, txde, shape_f, device=a.device, sign=1)
    out = None
    for k, xa in enumerate(xs):
        out = vb.add_angle(out, k, xa)
    vol = out.T.reshape(a.frames, 1, len(z), len(x)).cpu().numpy()[:, 0]
    t_vol = time.time() - t
    err = np.abs(vol - ref).max() / np.abs(ref).max()
    print(f"plane vs volume beamformer at y=0: max relative difference {err:.2e} "
          f"(plane {t_ref:.1f}s, volume {t_vol:.1f}s on {a.device})")
    if err > 1e-3:
        raise SystemExit("MISMATCH")


if __name__ == "__main__":
    main()
