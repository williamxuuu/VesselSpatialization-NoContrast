"""Collect per-recording outputs into the compact bundle read by the analysis scripts.

Inputs: work/features (acqNNN.npz), work/perrec (rec_NNN.npz), work/beatlocked (bl_NNN.npz).
Outputs in --out:
  meta.npz              per-recording QC and heart-rate fits, mean bubble-power and B-mode maps
  global_lag1.npz       whole-slice channel-domain lag-1 products (cardiac phase input)
  rel_fc{f}.npy         per-recording relative heartbeat maps at each candidate heart rate f
  beatlocked_{beat,ctrl}.npy, beatlocked_meta.npz   heartbeat-locked local motion and global pulse coefficients

    python -I scripts/build_bundle.py --work work --out work/bundle
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="work"); ap.add_argument("--out", default="work/bundle")
    a = ap.parse_args()
    W, O = Path(a.work), Path(a.out); O.mkdir(parents=True, exist_ok=True)

    recs = sorted((W / "perrec").glob("rec_[0-9][0-9][0-9].npz"))
    acq = np.array([int(f.stem[4:]) for f in recs])
    R = [np.load(f) for f in recs]
    np.savez(O / "meta.npz", acq=acq, r2=np.stack([r["r2"] for r in R]), g_abs=np.stack([r["g_abs"] for r in R]),
             coh=np.array([float(r["coh"]) for r in R]), bulk_um=np.array([float(r["bulk_um"]) for r in R]),
             r2_grid=R[0]["r2_grid"], rel_grid=R[0]["rel_grid"],
             blood=np.mean([r["pd_blood"] for r in R], 0), bmode=np.mean([r["bmode"] for r in R], 0))
    for j, fc in enumerate(R[0]["rel_grid"]):
        np.save(O / f"rel_fc{fc:.2f}.npy", np.stack([r["rel"][j] for r in R]))

    feats = [np.load(W / "features" / f"acq{i:03d}.npz") for i in acq]
    np.savez(O / "global_lag1.npz", acq=acq, chan_lag1=np.stack([f["chan_lag1"] for f in feats]),
             band_edges=feats[0]["band_edges"])
    del feats

    B = [np.load(W / "beatlocked" / f"bl_{i:03d}.npz") for i in acq]
    for name in ("beat", "ctrl"):
        np.save(O / f"beatlocked_{name}.npy", np.stack([np.stack([b[f"{name}_h1"], b[f"{name}_h2"]]) for b in B]))
    np.savez(O / "beatlocked_meta.npz", acq=acq,
             **{f"{n}_{k}": np.array([b[f"{n}_{k}"] for b in B]) for n in ("beat", "ctrl") for k in ("g1", "g2")},
             beat_nvalid=np.array([int(b["beat_nvalid"]) for b in B]))
    print(f"bundle written to {O} ({len(acq)} recordings)")


if __name__ == "__main__":
    main()
