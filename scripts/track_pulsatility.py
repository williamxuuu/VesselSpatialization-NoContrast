"""Cardiac-gated ULM: heartbeat pulsatility of bubble tracks, per vessel segment, for an artery/vein split.

Input: a braindump (ultratrace-ulm) track pickle made with --output-per-acq (tracks never span recordings), plus the
ECG-free cardiac phase of every frame (assets/beat_phase.npz). Every track point gets its recording, frame, cardiac phase
and full 3D velocity. Points are pooled into small spatial bins ("segments"); one sample per track pass through a bin
(mean speed, circular-mean phase), so a long slow bubble does not count as many independent samples.

Per segment, the first harmonic of speed against cardiac phase gives a pulsatility index PI = 2|c1| / mean speed
(= (v_max - v_min) / v_mean for a sinusoidal pulse) and a Rayleigh-type p value. Everything is repeated with the 0.6 s
control rhythm (the noise floor of PI) and on the two halves of the session (reproducibility).

Each track then gets a continuous artery score: the track-pass-weighted mean of (PI - control-rhythm PI) over the
segments it crosses. High = artery-like (pulsatile), low = vein-like (steady).

    python -I scripts/track_pulsatility.py --tracks TRACKS.pkl --out results/ulm_pulsatility [--source-ids 40,41,...]
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

FS = 222.4306816130359


def load_tracks(path: Path):
    with open(path, "rb") as f:
        d = pickle.load(f)
    key = "tracks_smoothed" if d.get("tracks_smoothed") else "tracks"
    return d, d[key], key


def harmonic(speed, phase):
    """First harmonic of speed vs phase over samples; returns (mean, |c1|, Rayleigh-type p)."""
    n = len(speed)
    m = speed.mean(); s = speed - m
    z = np.exp(-2j * np.pi * phase)
    c = 2.0 / n * np.sum(s * z)
    den = np.sum(s ** 2)
    R = np.abs(np.sum(s * z)) ** 2 / den if den > 0 else 0.0
    return m, np.abs(c), float(np.exp(-R))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--phase", default="assets/beat_phase.npz")
    ap.add_argument("--qc", default="results/motion_maps/summary.json")
    ap.add_argument("--source-ids", default="", help="original recording id of each beamformed acquisition (comma list); default identity")
    ap.add_argument("--bin-mm", type=float, default=0.5)
    ap.add_argument("--min-passes", type=int, default=12, help="track passes a segment needs to be scored")
    ap.add_argument("--min-len", type=int, default=10)
    a = ap.parse_args()
    O = Path(a.out); O.mkdir(parents=True, exist_ok=True)

    d, tracks, key = load_tracks(Path(a.tracks))
    fp = int(d["frames_per_acq"]); sel = [int(v) for v in d.get("params", {}).get("selected_acq_ids", range(d["n_acquisitions"]))]
    src = [int(v) for v in a.source_ids.split(",")] if a.source_ids else None
    P = np.load(a.phase); row = {int(v): i for i, v in enumerate(P["acq"])}
    excluded = set(json.loads(Path(a.qc).read_text()).get("excluded_high_motion", [])) if Path(a.qc).exists() else set()

    # ---- per point: recording, frame, phase, 3D velocity
    pts = {k: [] for k in ("tid", "x", "y", "z", "vx", "vy", "vz", "speed", "ph", "phc", "acq")}
    n_cross = n_excl = 0
    for ti, t in enumerate(tracks):
        pos = np.asarray(t["positions"], np.float64); fr = np.asarray(t["frames"], np.float64)
        if len(pos) < a.min_len:
            continue
        order = (np.round(fr).astype(int) // fp)
        if order.min() != order.max():
            n_cross += 1; continue
        acq_b = sel[order[0]]; acq = src[acq_b] if src else acq_b
        if acq in excluded or acq not in row:
            n_excl += 1; continue
        fia = np.clip(np.round(fr).astype(int) - order[0] * fp, 0, fp - 1)
        vel = np.gradient(pos, fr, axis=0) * FS                         # mm/s, full 3D
        ph = P["phase"][row[acq]][fia].astype(float); phc = P["phase_ctrl"][row[acq]][fia].astype(float)
        ok = np.isfinite(ph) & np.isfinite(phc)
        for k, v in (("tid", np.full(len(pos), ti)), ("x", pos[:, 0]), ("y", pos[:, 1]), ("z", pos[:, 2]),
                     ("vx", vel[:, 0]), ("vy", vel[:, 1]), ("vz", vel[:, 2]), ("speed", np.linalg.norm(vel, axis=1)),
                     ("ph", ph), ("phc", phc), ("acq", np.full(len(pos), acq))):
            pts[k].append(v[ok])
    pts = {k: np.concatenate(v) for k, v in pts.items()}
    n_pts = len(pts["tid"]); n_trk = len(np.unique(pts["tid"]))
    print(f"{key}: {len(tracks)} tracks; used {n_trk} ({n_pts} points); dropped {n_cross} crossing recordings, {n_excl} excluded/unknown", flush=True)

    # ---- global check: pooled speed vs phase, heartbeat vs control
    glob = {}
    for nm, ph in (("beat", pts["ph"]), ("ctrl", pts["phc"])):
        m, c, p = harmonic(pts["speed"], ph)
        hist = [float(np.median(pts["speed"][(ph >= b / 10) & (ph < (b + 1) / 10)])) for b in range(10)]
        glob[nm] = dict(mean_speed_mm_s=m, PI=2 * c / m, p=p, median_speed_by_phase_decile=hist)
    print("global:", {k: (round(v["PI"], 4), v["p"]) for k, v in glob.items()}, flush=True)

    # ---- segments: one sample per (track, bin) pass
    b = a.bin_mm
    keyb = np.stack([np.floor(pts[c] / b).astype(np.int64) for c in ("x", "y", "z")], 1)
    _, bin_id = np.unique(keyb, axis=0, return_inverse=True); bin_id = bin_id.ravel()
    pass_key = bin_id.astype(np.int64) * (int(pts["tid"].max()) + 1) + pts["tid"]
    uk, inv, cnt = np.unique(pass_key, return_inverse=True, return_counts=True); inv = inv.ravel()
    def pass_mean(v):
        return np.bincount(inv, v, len(uk)) / cnt
    def pass_phase(ph):
        z = np.bincount(inv, np.cos(2 * np.pi * ph), len(uk)) + 1j * np.bincount(inv, np.sin(2 * np.pi * ph), len(uk))
        return (np.angle(z) / (2 * np.pi)) % 1.0
    pb = uk // (int(pts["tid"].max()) + 1); ptid = uk % (int(pts["tid"].max()) + 1)
    ps = pass_mean(pts["speed"]); pph = pass_phase(pts["ph"]); pphc = pass_phase(pts["phc"])
    pacq = np.round(pass_mean(pts["acq"].astype(float))).astype(int)
    centre = np.stack([pass_mean(pts[c]) for c in ("x", "y", "z")], 1)
    vmean = np.stack([pass_mean(pts[c]) for c in ("vx", "vy", "vz")], 1)

    order_b = np.argsort(pb, kind="stable"); bounds = np.searchsorted(pb[order_b], np.arange(pb.max() + 2))
    seg = []
    for s_ in range(pb.max() + 1):
        idx = order_b[bounds[s_]:bounds[s_ + 1]]
        if len(idx) < a.min_passes:
            continue
        r = dict(bin=int(s_), n_passes=int(len(idx)), n_recordings=int(len(np.unique(pacq[idx]))),
                 centre_mm=centre[idx].mean(0).round(3).tolist(), mean_velocity_mm_s=vmean[idx].mean(0).round(3).tolist())
        for nm, ph in (("beat", pph), ("ctrl", pphc)):
            m, c, p = harmonic(ps[idx], ph[idx]); r[f"PI_{nm}"] = float(2 * c / m) if m > 0 else np.nan; r[f"p_{nm}"] = p
        r["mean_speed_mm_s"] = float(ps[idx].mean())
        for h, sel_h in (("first", pacq[idx] < 108), ("second", pacq[idx] >= 108)):
            ih = idx[sel_h]
            r[f"PI_beat_{h}"] = float(2 * harmonic(ps[ih], pph[ih])[1] / ps[ih].mean()) if len(ih) >= a.min_passes // 2 else np.nan
        seg.append(r)
    print(f"segments scored: {len(seg)} (bin {b} mm, >= {a.min_passes} passes)", flush=True)

    out = dict(tracks_key=key, n_tracks_used=n_trk, n_points=n_pts, dropped_crossing=n_cross, dropped_excluded=n_excl,
               bin_mm=b, min_passes=a.min_passes, global_=glob, n_segments=len(seg))
    if seg:
        pib, pic = np.array([s["PI_beat"] for s in seg]), np.array([s["PI_ctrl"] for s in seg])
        pbt, pct = np.array([s["p_beat"] for s in seg]), np.array([s["p_ctrl"] for s in seg])
        h1, h2 = np.array([s["PI_beat_first"] for s in seg]), np.array([s["PI_beat_second"] for s in seg])
        ok = np.isfinite(h1) & np.isfinite(h2)
        out["segments_summary"] = dict(
            PI_beat_median=float(np.nanmedian(pib)), PI_ctrl_median=float(np.nanmedian(pic)),
            frac_p_lt_0p01_beat=float((pbt < 0.01).mean()), frac_p_lt_0p01_ctrl=float((pct < 0.01).mean()),
            halves_r=float(np.corrcoef(h1[ok], h2[ok])[0, 1]) if ok.sum() > 5 else None, n_halves=int(ok.sum()),
            passes_median=float(np.median([s["n_passes"] for s in seg])))
        print("segments:", out["segments_summary"], flush=True)

        # ---- per-track artery score: pass-weighted mean of (PI_beat - median control PI) over scored segments
        ctrl0 = float(np.nanmedian(pic)); score_of_bin = {s["bin"]: s["PI_beat"] - ctrl0 for s in seg}
        tsum, tw = {}, {}
        for bi, ti in zip(pb, ptid):
            if bi in score_of_bin:
                tsum[ti] = tsum.get(ti, 0.0) + score_of_bin[bi]; tw[ti] = tw.get(ti, 0) + 1
        tscore = {int(t): tsum[t] / tw[t] for t in tsum}
        out["tracks_scored"] = len(tscore)
        np.savez_compressed(O / "track_scores.npz", track_index=np.array(list(tscore), np.int32),
                            artery_score=np.array(list(tscore.values()), np.float32),
                            n_segments=np.array([tw[t] for t in tscore], np.int32))
    (O / "segments.json").write_text(json.dumps(seg))
    (O / "summary.json").write_text(json.dumps(out, indent=1, default=float))
    print("wrote", O, flush=True)


if __name__ == "__main__":
    main()
