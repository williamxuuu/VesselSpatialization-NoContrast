"""Export ULM tracks with their artery score into a static artery/vein viewer bundle (viewer/av/index.html + data).

Binary layout of data/tracks_av.bin (little endian):
    header (64 bytes): char[4] "AVT1", uint32 n_tracks, uint32 n_points, float32 max_speed (mm/s),
                       3 x float32 bounds_min, 3 x float32 bounds_max, float32 heart_period_s, padding
    track table (n_tracks x 16 bytes): uint32 point_offset, uint32 length, float32 score, float32 confidence
    points (n_points x 16 bytes): float32 x, y, z (mm; z = -depth so the brain surface is up), float32 speed (mm/s)

score: signed artery score scaled to [-1, 1] (positive = artery, negative = vein). confidence in [0, 1].
Tracks without a scored segment get confidence 0 and are hidden by default in the viewer.

    python -I scripts/export_av_viewer.py --tracks TRACKS.pkl --scores results/ulm_pulsatility/track_scores.npz --out OUTDIR
"""
from __future__ import annotations

import argparse
import pickle
import shutil
import struct
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

FS = 222.4306816130359


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", required=True); ap.add_argument("--scores", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--min-length", type=int, default=35); ap.add_argument("--max-points", type=int, default=6_000_000)
    ap.add_argument("--heart-period-s", type=float, default=0.80)
    ap.add_argument("--only-scored", action="store_true")
    a = ap.parse_args()
    with open(a.tracks, "rb") as f:
        d = pickle.load(f)
    tracks = d["tracks_smoothed"] if d.get("tracks_smoothed") else d["tracks"]
    S = np.load(a.scores)
    score = dict(zip(S["track_index"].tolist(), S["artery_score"].tolist()))
    nseg = dict(zip(S["track_index"].tolist(), S["n_segments"].tolist()))
    vals = np.array(list(score.values())) if score else np.array([0.0])
    scale = float(np.percentile(np.abs(vals), 95)) or 1.0                  # robust scale -> [-1, 1]

    keep = [i for i, t in enumerate(tracks) if len(t["positions"]) >= a.min_length and (not a.only_scored or i in score)]
    rng = np.random.default_rng(0); rng.shuffle(keep)
    rows, pts, total = [], [], 0
    for i in keep:
        t = tracks[i]; p = np.asarray(t["positions"], np.float64); fr = np.asarray(t["frames"], np.float64)
        if total + len(p) > a.max_points:
            break
        v = np.gradient(p, fr, axis=0) * FS
        if len(p) > 20:
            v = gaussian_filter1d(v, 3, axis=0)
        sp = np.linalg.norm(v, axis=1)
        s = float(np.clip(score.get(i, 0.0) / scale, -1, 1))
        conf = float(np.clip(abs(s), 0, 1) * min(1.0, nseg.get(i, 0) / 3)) if i in score else 0.0
        rows.append((total, len(p), s, conf))
        pts.append(np.column_stack([p[:, 0], p[:, 1], -p[:, 2], sp]).astype(np.float32)); total += len(p)
    P = np.concatenate(pts)
    bmin, bmax = P[:, :3].min(0), P[:, :3].max(0)
    max_speed = float(np.percentile(P[:, 3], 99))
    O = Path(a.out); (O / "data").mkdir(parents=True, exist_ok=True)
    with open(O / "data" / "tracks_av.bin", "wb") as f:
        hdr = b"AVT1" + struct.pack("<II f 3f 3f f", len(rows), total, max_speed, *bmin, *bmax, a.heart_period_s)
        f.write(hdr.ljust(64, b"\0"))
        f.write(b"".join(struct.pack("<IIff", *r) for r in rows))
        f.write(P.tobytes())
    shutil.copy(Path(__file__).resolve().parents[1] / "viewer" / "av" / "index.html", O / "index.html")
    n_art = sum(1 for r in rows if r[3] > 0 and r[2] > 0); n_vein = sum(1 for r in rows if r[3] > 0 and r[2] < 0)
    print(f"wrote {O}: {len(rows)} tracks, {total} points ({(O / 'data' / 'tracks_av.bin').stat().st_size / 1e6:.1f} MB); "
          f"scored artery {n_art}, vein {n_vein}, unscored {len(rows) - n_art - n_vein}")


if __name__ == "__main__":
    main()
