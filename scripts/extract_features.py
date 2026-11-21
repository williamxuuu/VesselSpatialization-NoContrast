"""Stream acquisitions -> per-acquisition feature files, discarding raw IQ as it goes.

Resumable: an acquisition whose feature file already exists is skipped.

    python -I scripts/extract_features.py configs/default.toml --start 0 --stop 216
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vsnc.beamform import SliceBeamformer, make_grid  # noqa: E402
from vsnc.features import channel_features, slice_features, tissue_sweep  # noqa: E402
from vsnc.io import UltratraceSource, load_config, preprocess  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--start", type=int)
    ap.add_argument("--stop", type=int)
    ap.add_argument("--drop-cache", action="store_true", help="delete locally cached raw IQ after use")
    ap.add_argument("--sweep-cutoffs", default=None,
                    help="comma list of SVD tissue cutoffs; writes acqNNN_sweep.npz with tissue features per cutoff only")
    a = ap.parse_args()

    conf = load_config(a.config)
    d, out = conf["data"], conf["output"]
    start = a.start if a.start is not None else d["acquisitions"]["start"]
    stop = a.stop if a.stop is not None else d["acquisitions"]["stop"]
    fdir = Path(out["features_dir"]); fdir.mkdir(parents=True, exist_ok=True)
    src = UltratraceSource(d["url"], d["user_agent"], d.get("local_cache"))
    cfg = src.config()
    (fdir / "acq_config.json").write_text(json.dumps(cfg, indent=1, default=float))
    grid = make_grid(cfg, conf["slice"])
    np.savez(fdir / "grid.npz", x_m=grid.x_m, z_m=grid.z_m, y_m=grid.y_m)
    bfm = None

    for acq in range(start, stop):
        sweep = [int(v) for v in a.sweep_cutoffs.split(",")] if a.sweep_cutoffs else None
        dest = fdir / (f"acq{acq:03d}_sweep.npz" if sweep else f"acq{acq:03d}.npz")
        if dest.exists():
            print(f"[skip] acq {acq}", flush=True)
            continue
        t0 = time.time()
        rec = src.read(acq)
        t_read = time.time() - t0
        x = preprocess(rec.iq, cfg["mean_subtract_channels"])
        del rec.iq
        if bfm is None:
            bfm = SliceBeamformer(cfg, grid, rec.tx_delays, rec.tx_delays_elev, x.shape, cache_dir=out["cache_dir"])
        t1 = time.time()
        if sweep:
            bf = bfm(x)
            del x
            feats = tissue_sweep(bf, sweep)
            feats["cutoffs"] = np.array(sweep)
        else:
            feats = channel_features(x, conf["motion"]["depth_bands"])
            bf = bfm(x)
            del x
            feats.update(slice_features(bf, conf["clutter"]["svd_tissue_components"]))
        del bf
        tmp = dest.with_suffix(".tmp.npz")
        np.savez(tmp, acq=acq, bf_sign=bfm.sign, **feats)
        tmp.rename(dest)
        if a.drop_cache:
            src.drop_cache(acq)
        print(f"[done] acq {acq}: read {t_read:.0f}s, features {time.time() - t1:.0f}s", flush=True)


if __name__ == "__main__":
    main()
