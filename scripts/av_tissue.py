"""Contrast-free spatialization against the ULM artery/vein answer key.

Does heartbeat-locked TISSUE motion (no bubbles) mark where vessels are, and does it differ between arteries and veins?
The answer key is the ULM vessel graph from av_topology.py: centrelines with flow direction, a subset labelled artery
(diverging junctions) or vein (converging). Tissue maps are the 3D per-recording heartbeat-locked tissue fields from
process_3d.py (work/3d), reduced exactly as in analyze_3d.py: rotated by the global pulse, per-half means, cubic trend
removed.

  0. registration: ULM track density vs the 3D bubble power map, cross-correlated over integer shifts;
  1. tissue pulse power (cross-half product, unbiased) inside 0.6 mm tubes around artery / vein / all ULM centrelines and
     in 1-2 mm rings around them, minus far tissue; null = the same tube shifted 3-12 mm (200 shifts); artery - vein also
     tested by permuting labels across labelled branches;
  2. localization: tissue amplitude from one half (1 mm smoothing) ranks voxels; AUC for each tube vs shifted tubes.
  Everything is repeated with the control rhythm.

    python -I scripts/av_tissue.py --graph results/av_topology --tracks /path/tracks_all.pkl --out results/av_tissue
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_3d as A3  # noqa: E402
import av_topology as AT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default="results/av_topology"); ap.add_argument("--tracks", required=True)
    ap.add_argument("--vols", default="work/3d"); ap.add_argument("--out", default="results/av_tissue")
    ap.add_argument("--qc", default="results/motion_maps/summary.json"); ap.add_argument("--phase", default="assets/beat_phase.npz")
    ap.add_argument("--tube-mm", type=float, default=0.6); ap.add_argument("--n-null", type=int, default=200)
    a = ap.parse_args(); t0 = time.time(); O = Path(a.out); O.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)

    # ---- 3D tissue fields (as analyze_3d.py)
    Vd = Path(a.vols); g = np.load(Vd / "grid.npz"); y, z, x = g["y_m"] * 1e3, g["z_m"] * 1e3, g["x_m"] * 1e3   # mm
    dy, dz, dx = y[1] - y[0], z[1] - z[0], x[1] - x[0]; shape = (len(y), len(z), len(x))
    excluded = set(json.loads(Path(a.qc).read_text()).get("excluded_high_motion", []))
    files = [f for f in sorted(Vd.glob("vol_[0-9][0-9][0-9].npz")) if int(f.stem[4:]) not in excluded]
    acqs = [int(f.stem[4:]) for f in files]
    halves = {"first": {i for i in acqs if i < 108}, "second": {i for i in acqs if i >= 108}}
    ref = {nm: np.mean([complex(np.load(f)[f"tis_{nm}_g1"]) for f in files]) for nm in ("beat", "ctrl")}
    acc = A3.accumulate(files, halves, ref)
    mean_h = lambda k, h: acc[h][k] / np.maximum(acc[h][k + "_cnt"], 1)  # noqa: E731
    valid = np.zeros(shape, bool); valid[:, 8:-8, 8:-8] = True; valid &= (z[None, :, None] < 38.5)
    P = A3.poly3(shape, y * 1e-3, z * 1e-3, x * 1e-3)[valid.ravel()]; Q, _ = np.linalg.qr(P)
    def resid(m):
        v = m[valid]; o = np.zeros(shape, m.dtype); o[valid] = v - Q @ (Q.T @ v); return o
    tis = {nm: {h: resid(mean_h(f"tis_{nm}_h1", h)) for h in halves} for nm in ("beat", "ctrl")}
    print(f"3D: {len(files)} recordings, grid {shape}, voxel {dy:.2f}x{dz:.2f}x{dx:.2f} mm ({time.time()-t0:.0f}s)", flush=True)

    # ---- ULM: track density on the 3D grid (registration) and labelled centrelines
    pts = AT.load_points(a.tracks, a.phase, a.qc)
    def to_idx(p):   # ULM positions are (x, y, z) mm
        return np.stack([np.round((p[:, 1] - y[0]) / dy), np.round((p[:, 2] - z[0]) / dz), np.round((p[:, 0] - x[0]) / dx)], 1).astype(int)
    ii = to_idx(pts["pos"]); inb = np.all((ii >= 0) & (ii < np.array(shape)), 1)
    dens = np.zeros(shape); np.add.at(dens, tuple(ii[inb].T), 1)
    pd = np.log10(np.maximum(mean_h("pd_mean", "first") + mean_h("pd_mean", "second"), 1e-30))
    def zs(v):
        v = v[valid]; return (v - v.mean()) / v.std()
    ds = gaussian_filter(np.log1p(dens), 1.0); best = None; reg = {}
    for sy in range(-2, 3):
        for sz in range(-8, 9, 2):
            for sx in range(-8, 9, 2):
                r = float(np.mean(zs(np.roll(ds, (sy, sz, sx), (0, 1, 2))) * zs(pd)))
                reg[(sy, sz, sx)] = r
                if best is None or r > best[0]:
                    best = (r, (sy, sz, sx))
    r0 = reg[(0, 0, 0)]
    print(f"registration: r(ULM density, 3D bubble power) at zero shift {r0:.3f}; best {best[0]:.3f} at shift (vox y,z,x) {best[1]}", flush=True)

    G = np.load(Path(a.graph) / "graph.npz"); xyz = G["xyz"]; ptr = G["path_ptr"]; pn = G["path_nodes"]; lab = G["branch_label"]
    def tube(branch_ids, r_mm):
        M = np.zeros(shape, bool)
        for b in branch_ids:
            p = xyz[pn[ptr[b]:ptr[b + 1]]]
            # densify the path so tubes are continuous at 0.1 mm spacing
            seg = [p[0]] + [p[k - 1] + (p[k] - p[k - 1]) * t for k in range(1, len(p)) for t in np.linspace(0.1, 1, 5)]
            jj = to_idx(np.array(seg)); jj = jj[np.all((jj >= 0) & (jj < np.array(shape)), 1)]
            M[tuple(jj.T)] = True
        d = distance_transform_edt(~M, sampling=(dy, dz, dx))
        return d
    nb = len(ptr) - 1
    groups = {"artery": np.where(lab > 0)[0], "vein": np.where(lab < 0)[0], "all_vessels": np.arange(nb)}
    dist = {k: tube(v, a.tube_mm) for k, v in groups.items()}
    masks = {k: (d <= a.tube_mm) & valid for k, d in dist.items()}
    rings = {k: (d > 1.0) & (d <= 2.0) & valid for k, d in dist.items()}
    far = (dist["all_vessels"] > 3.0) & valid
    for k in groups:
        print(f"  {k}: {len(groups[k])} branches, tube {int(masks[k].sum())} voxels, ring {int(rings[k].sum())}", flush=True)

    shifts = []
    while len(shifts) < a.n_null:
        sz_, sx_ = rng.uniform(-12, 12, 2)
        if np.hypot(sz_, sx_) >= 3:
            shifts.append((int(round(sz_ / dz)), int(round(sx_ / dx))))
    out = dict(n_recordings={h: len(v) for h, v in halves.items()}, registration=dict(r_zero_shift=r0, r_best=best[0], best_shift_vox_yzx=list(best[1])),
               voxels={k: int(m.sum()) for k, m in masks.items()}, branches={k: int(len(v)) for k, v in groups.items()})

    # ---- 1. tissue pulse power near vessels
    res = {}
    for nm in ("beat", "ctrl"):
        pw = np.real(tis[nm]["first"] * np.conj(tis[nm]["second"]))
        def diff(M, Fm):
            return float(pw[M].mean() - pw[Fm].mean()) if M.sum() >= 10 else np.nan
        for region, Ms in (("tube", masks), ("ring", rings)):
            for k, M in Ms.items():
                obs = diff(M, far); nd = []
                for iz, ix in shifts:
                    Msh = np.roll(M, (iz, ix), (1, 2)) & valid
                    if Msh.sum() >= 0.5 * M.sum():
                        nd.append(diff(Msh, valid & ~binary_dilation(Msh, np.ones((3, 11, 9)))))
                nd = np.array(nd)
                res[f"{nm}/{region}/{k}"] = dict(diff_um2=obs, shifted_median=float(np.median(nd)), p=float((1 + (nd >= obs).sum()) / (len(nd) + 1)))
                print(f"tissue pulse power {nm} {region:4s} {k:11s}: {obs:+.3f} um^2 vs far; shifted {np.median(nd):+.3f}; p={res[f'{nm}/{region}/{k}']['p']:.3f}", flush=True)
        # artery - vein, label permutation across labelled branches
        labeled = np.concatenate([groups["artery"], groups["vein"]]); is_a = np.r_[np.ones(len(groups["artery"])), np.zeros(len(groups["vein"]))].astype(bool)
        bmask = {b: (tube([b], a.tube_mm) <= a.tube_mm) & valid for b in labeled}
        bsum = {b: (pw[m].sum(), m.sum()) for b, m in bmask.items()}
        def av(sel):
            A_ = [bsum[b] for b in labeled[sel]]; V_ = [bsum[b] for b in labeled[~sel]]
            na, nv = sum(c for _, c in A_), sum(c for _, c in V_)
            return (sum(s for s, _ in A_) / na - sum(s for s, _ in V_) / nv) if na >= 10 and nv >= 10 else np.nan
        obs = av(is_a); nd = np.array([av(rng.permutation(is_a)) for _ in range(2000)]); nd = nd[np.isfinite(nd)]
        res[f"{nm}/artery_minus_vein"] = dict(diff_um2=float(obs), p_label_perm=float((1 + (nd >= obs).sum()) / (len(nd) + 1)) if len(nd) else np.nan)
        print(f"tissue pulse power {nm} artery - vein tube: {obs:+.3f} um^2, label-permutation p={res[f'{nm}/artery_minus_vein']['p_label_perm']:.3f}", flush=True)
    out["tissue_pulse_power"] = res

    # ---- 2. localization from tissue alone (one half), AUC per tube vs shifted tubes
    s1 = (1.0 / dy, 1.0 / dz, 1.0 / dx); loc = {}
    def ranks(sc):
        r = np.zeros(shape); v = sc[valid]; o = np.argsort(v, kind="stable"); rv = np.empty(len(v)); rv[o] = np.arange(1, len(v) + 1); r[valid] = rv; return r
    def auc(rk, M):
        n1 = int(M.sum()); n0 = int(valid.sum()) - n1
        return float((rk[M].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else np.nan
    for nm in ("beat", "ctrl"):
        for h in halves:
            rk = ranks(gaussian_filter(np.abs(tis[nm][h]), s1))
            for k, M in masks.items():
                if M.sum() < 10:
                    continue
                obs = auc(rk, M); nd = []
                for iz, ix in shifts:
                    Msh = np.roll(M, (iz, ix), (1, 2)) & valid
                    if Msh.sum() >= 0.5 * M.sum():
                        nd.append(auc(rk, Msh))
                nd = np.array(nd)
                loc[f"{nm}/{k}/tissue_{h}"] = dict(auc=obs, shifted_median=float(np.median(nd)), shifted_q95=float(np.percentile(nd, 95)),
                                                   p=float((1 + (nd >= obs).sum()) / (len(nd) + 1)))
                print(f"localization {nm} {k:11s} (tissue {h:6s}): AUC {obs:.3f}, shifted {np.median(nd):.3f} [95% {np.percentile(nd, 95):.3f}], "
                      f"p={loc[f'{nm}/{k}/tissue_{h}']['p']:.3f}", flush=True)
    out["localization"] = loc
    (O / "summary.json").write_text(json.dumps(out, indent=1, default=float))
    np.savez_compressed(O / "maps.npz", tissue_power=np.real(tis["beat"]["first"] * np.conj(tis["beat"]["second"])).astype(np.float32),
                        artery=masks["artery"], vein=masks["vein"], vessels=masks["all_vessels"], valid=valid, ulm_density=dens.astype(np.float32),
                        y_mm=y, z_mm=z, x_mm=x)
    print(f"done in {time.time()-t0:.0f}s -> {O}", flush=True)


if __name__ == "__main__":
    main()
