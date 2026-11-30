"""Analysis of the 3D outputs (work/3d/vol_NNN.npz from scripts/process_3d.py). Runs on a CPU node.

  1. Pulsatile flow in 3D: per-voxel Rayleigh test of the heartbeat-locked blood velocity across recordings,
     split-half reproducibility, against the 0.6 s control rhythm.
  2. 3D vessel map: consistent blood flow (same direction, >= 2 mm/s in both halves) or bubble brightness
     (>= 2 dB above the 3 mm local background), components >= 2 mm^3.
  3. Tissue motion vs blood: (a) tissue pulse power in the pulsatile-flow region vs > 2 mm away; (b) the forward model
     of vessel pulsation with the 3D vessel map as sources; both against shifted maps, map and motion from opposite
     halves of the session where it matters.
  4. Stronger clutter filter (SVD band 96-180): does its power pulse with the heartbeat, and where?

Outputs (small; safe to commit): results/3d/summary.json, results/3d/volume_3d.png, results/3d/projections.npz.

    python -I scripts/analyze_3d.py --vols work/3d --out results/3d
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter, label
from scipy.signal import fftconvolve

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vsnc import forward as FW  # noqa: E402
from vsnc.plotting import GRID, INK, MUTED, SERIES, title  # noqa: E402

CPLX = ("tis_beat_h1", "tis_ctrl_h1", "vel_beat_h1", "vel_ctrl_h1", "band_beat_h1", "band_ctrl_h1")
REAL = ("vel_mean", "pd_mean", "band_mean")


def cplx(f, k):
    return f[k + "_re"].astype(np.float32) + 1j * f[k + "_im"].astype(np.float32)


def accumulate(files, halves, ref):
    """Per half: sums of each complex map (tissue rotated by the global pulse), sums of |.|^2, sums of real maps."""
    acc = {h: {} for h in halves}
    for f_path in files:
        f = np.load(f_path); acq = int(f["acq"]); h = next((k for k, v in halves.items() if acq in v), None)
        if h is None:
            continue
        A = acc[h]; A["n"] = A.get("n", 0) + 1
        for k in CPLX:
            with np.errstate(invalid="ignore"):
                c = cplx(f, k)
            if k.startswith("tis_"):
                c = c * np.conj(ref[k[4:8]]) / abs(ref[k[4:8]])
            ok = np.isfinite(c); c = np.where(ok, c, 0)            # float16 overflow (inf) in a few band voxels: skip them
            A[k] = A.get(k, 0) + c
            A[k + "_sq"] = A.get(k + "_sq", 0) + np.abs(c) ** 2
            A[k + "_cnt"] = A.get(k + "_cnt", 0) + ok.astype(np.float32)
        for k in REAL:
            v = f[k].astype(np.float32)
            v = 10 ** v if k != "vel_mean" else v                 # powers are stored as log10
            ok = np.isfinite(v); v = np.where(ok, v, 0)
            A[k] = A.get(k, 0) + v
            A[k + "_cnt"] = A.get(k + "_cnt", 0) + ok.astype(np.float32)
    return acc


def rayleigh(S, Q):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.exp(-np.nan_to_num(np.abs(S) ** 2 / Q))


def poly3(shape, y, z, x, order=3):
    Y, Z, X = np.meshgrid((y - y.mean()) / 5e-3, (z - z.mean()) / 10e-3, (x - x.mean()) / 10e-3, indexing="ij")
    return np.stack([Z ** i * X ** j * Y ** k for i in range(order + 1) for j in range(order + 1) for k in range(order + 1)
                     if i + j + k <= order], -1).reshape(-1, sum(1 for i in range(order + 1) for j in range(order + 1)
                                                                    for k in range(order + 1) if i + j + k <= order))


def kernels3d(dy, dz, dx, Ls, half=(6e-3, 15e-3, 15e-3), r0=0.5e-3):
    ky = np.arange(-int(half[0] / dy), int(half[0] / dy) + 1) * dy
    kz = np.arange(-int(half[1] / dz), int(half[1] / dz) + 1) * dz
    kx = np.arange(-int(half[2] / dx), int(half[2] / dx) + 1) * dx
    Y, Z, X = np.meshgrid(ky, kz, kx, indexing="ij"); R = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    K = {}
    for L in Ls:
        K[("mono", L)] = np.exp(-R / (L * 1e-3)).astype(np.float32)
        K[("dip", L)] = (Z / (R ** 2 + r0 ** 2) * np.exp(-R / (L * 1e-3)) * 1e-3).astype(np.float32)
    return K


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vols", default="work/3d"); ap.add_argument("--out", default="results/3d")
    ap.add_argument("--n-null", type=int, default=100)
    ap.add_argument("--qc", default="results/motion_maps/summary.json", help="2D summary listing recordings excluded for motion")
    a = ap.parse_args(); t0 = time.time()
    Vd, R = Path(a.vols), Path(a.out); R.mkdir(parents=True, exist_ok=True)
    g = np.load(Vd / "grid.npz"); y, z, x = g["y_m"], g["z_m"], g["x_m"]
    dy = float(y[1] - y[0]) if len(y) > 1 else 1e-3; dz, dx = float(z[1] - z[0]), float(x[1] - x[0])
    files = sorted(Vd.glob("vol_[0-9][0-9][0-9].npz"))
    excluded = set(json.loads(Path(a.qc).read_text()).get("excluded_high_motion", [])) if Path(a.qc).exists() else set()
    acqs = sorted(int(f.stem[4:]) for f in files if int(f.stem[4:]) not in excluded)
    halves = {"first": {i for i in acqs if i < 108}, "second": {i for i in acqs if i >= 108}}
    files = [f for f in files if int(f.stem[4:]) in set(acqs)]
    ref = {}
    for name in ("beat", "ctrl"):
        g1 = [complex(np.load(f)[f"tis_{name}_g1"]) for f in files]
        ref[name] = np.mean(g1)
    acc = accumulate(files, halves, ref)
    n = {h: acc[h].get("n", 0) for h in halves}
    print(f"{len(files)} recordings ({n['first']} + {n['second']}), grid {len(y)}x{len(z)}x{len(x)}, loaded in {time.time()-t0:.0f}s", flush=True)
    tot = lambda k: acc["first"][k] + acc["second"][k]  # noqa: E731
    mean_h = lambda k, h: acc[h][k] / np.maximum(acc[h][k + "_cnt"], 1)  # noqa: E731  (per-voxel count of finite values)
    n_skipped = {k: int(sum((acc[h]["n"] - acc[h][k + "_cnt"]).sum() for h in halves)) for k in CPLX + REAL}
    shape = (len(y), len(z), len(x))
    valid = np.zeros(shape, bool); valid[:, 8:-8, 8:-8] = True; valid &= (z[None, :, None] < 0.0385)
    out = dict(n_recordings=n, grid=dict(n_y=len(y), n_z=len(z), n_x=len(x), y_mm=[float(y[0] * 1e3), float(y[-1] * 1e3)]),
               excluded=sorted(excluded), nonfinite_values_skipped={k: v for k, v in n_skipped.items() if v})
    print("non-finite values skipped:", out["nonfinite_values_skipped"], flush=True)

    # ---- 1. pulsatile flow
    p_beat = rayleigh(tot("vel_beat_h1"), tot("vel_beat_h1_sq")); p_ctrl = rayleigh(tot("vel_ctrl_h1"), tot("vel_ctrl_h1_sq"))
    amp = np.abs(tot("vel_beat_h1")) / (n["first"] + n["second"]); amp_c = np.abs(tot("vel_ctrl_h1")) / (n["first"] + n["second"])
    a1, a2 = np.abs(mean_h("vel_beat_h1", "first")), np.abs(mean_h("vel_beat_h1", "second"))
    c1, c2 = np.abs(mean_h("vel_ctrl_h1", "first")), np.abs(mean_h("vel_ctrl_h1", "second"))
    out["pulsatile_flow"] = dict(frac_p_lt_1e3_beat=float((p_beat[valid] < 1e-3).mean()), frac_p_lt_1e3_ctrl=float((p_ctrl[valid] < 1e-3).mean()),
                                 halves_r_beat=float(np.corrcoef(a1[valid], a2[valid])[0, 1]),
                                 halves_r_ctrl=float(np.corrcoef(c1[valid], c2[valid])[0, 1]),
                                 frac_by_plane_beat=[float((p_beat[i][valid[i]] < 1e-3).mean()) for i in range(len(y))])
    print("pulsatile flow:", {k: v for k, v in out["pulsatile_flow"].items() if k != "frac_by_plane_beat"}, flush=True)

    # ---- 2. 3D vessel map
    v1, v2 = mean_h("vel_mean", "first"), mean_h("vel_mean", "second")
    flow = (np.sign(v1) == np.sign(v2)) & (np.minimum(np.abs(v1), np.abs(v2)) >= 2.0) & valid
    pdb = 10 * np.log10(np.maximum(tot("pd_mean"), 1e-30))
    sig = (1.0, 0.5e-3 / dz, 0.5e-3 / dx); sigb = (3e-3 / dy, 3e-3 / dz, 3e-3 / dx)
    w = valid.astype(float)
    ngf = lambda arr, s: gaussian_filter(arr * w, s) / np.maximum(gaussian_filter(w, s), 1e-6)  # noqa: E731
    bright = ((ngf(pdb, sig) - ngf(pdb, sigb)) > 2.0) & valid
    lab, _ = label(flow | bright); vol = np.bincount(lab.ravel()) * dy * dz * dx * 1e9; vol[0] = 0
    vessels = np.isin(lab, np.nonzero(vol >= 2.0)[0])
    out["vessels"] = dict(n=int((vol >= 2.0).sum()), volume_fraction=float(vessels[valid].mean()),
                          by_flow=float((vessels & flow).sum() / max(vessels.sum(), 1)), by_brightness=float((vessels & bright).sum() / max(vessels.sum(), 1)))
    print("vessels:", out["vessels"], flush=True)

    # ---- 3a. tissue pulse power where blood pulses (artery map from one half, tissue cross-half product)
    P = poly3(shape, y, z, x)[valid.ravel()]; Q, _ = np.linalg.qr(P)
    def resid(m):
        v = m[valid]; o = np.zeros(shape, m.dtype); o[valid] = v - Q @ (Q.T @ v); return o
    tis = {nm: {h: resid(mean_h(f"tis_{nm}_h1", h)) for h in halves} for nm in ("beat", "ctrl")}
    def artery(h):
        return (rayleigh(acc[h]["vel_beat_h1"], acc[h]["vel_beat_h1_sq"]) < 1e-4) & valid
    rng = np.random.default_rng(5)
    shifts = []
    while len(shifts) < max(a.n_null, 200):
        sz, sx = rng.uniform(-12e-3, 12e-3, 2)
        if np.hypot(sz, sx) >= 3e-3:
            shifts.append((int(round(sz / dz)), int(round(sx / dx))))
    dil = lambda M: binary_dilation(M, np.ones((max(1, int(2 * 2e-3 / dy) + 1), int(2 * 2e-3 / dz) + 1, int(2 * 2e-3 / dx) + 1)))  # noqa: E731
    power = {}
    for nm in ("beat", "ctrl"):
        pw = np.real(tis[nm]["first"] * np.conj(tis[nm]["second"]))
        for h in halves:
            M = artery(h); Fm = valid & ~dil(M)
            if M.sum() < 10:
                power[f"{nm}/arteries_from_{h}"] = dict(diff_um2=float("nan"), shifted_median=float("nan"), p=float("nan"), note="no pulsatile voxels")
                continue
            d = float(pw[M].mean() - pw[Fm].mean()); nd = []
            for iz, ix in shifts[:200]:
                Ms = np.roll(M, (iz, ix), (1, 2)) & valid
                if Ms.sum() >= 0.5 * M.sum():
                    nd.append(pw[Ms].mean() - pw[valid & ~dil(Ms)].mean())
            nd = np.array(nd)
            power[f"{nm}/arteries_from_{h}"] = dict(diff_um2=d, shifted_median=float(np.median(nd)), p=float((1 + (nd >= d).sum()) / (len(nd) + 1)))
            print(f"tissue pulse power {nm} (arteries from {h}): {d:+.3f} um^2, shifted {np.median(nd):+.3f}, p={power[f'{nm}/arteries_from_{h}']['p']:.3f}", flush=True)
    out["tissue_pulse_power"] = power

    # ---- 3b. forward model with the 3D vessel map as sources
    Ls = (1.0, 2.0, 4.0, 8.0); K = kernels3d(dy, dz, dx, Ls)
    y_tr = {nm: {h: mean_h(f"tis_{nm}_h1", h).real[valid] for h in halves} for nm in ("beat", "ctrl")}
    other = {"first": "second", "second": "first"}
    def r2(Am, yv, c):
        res = yv - Am @ c; dd = yv - yv.mean(); return 1 - res @ res / (dd @ dd)
    def fwd_gain(S, nm):
        D = {k: fftconvolve(S, v, mode="same")[valid] for k, v in K.items()}; gains = []
        for tr in halves:
            ytr, yte = y_tr[nm][tr], y_tr[nm][other[tr]]
            c0 = np.linalg.lstsq(P, ytr, rcond=None)[0]; base = r2(P, yte, c0); best = None
            for Lm in Ls:
                for Ld in Ls:
                    Am = np.column_stack([P, D[("mono", Lm)], D[("dip", Ld)]]); c = np.linalg.lstsq(Am, ytr, rcond=None)[0]
                    s = r2(Am, ytr, c)
                    if best is None or s > best[0]:
                        best = (s, Am, c)
            gains.append(r2(best[1], yte, best[2]) - base)
        return float(np.mean(gains))
    S = vessels.astype(np.float32); fwd = {}
    for nm in ("beat", "ctrl"):
        obs = fwd_gain(S, nm)
        ns = np.array([fwd_gain(np.roll(S, s, (1, 2)) * valid, nm) for s in shifts[:a.n_null]])
        fwd[nm] = dict(heldout_r2_gain=obs, shifted_median=float(np.median(ns)), shifted_q95=float(np.percentile(ns, 95)),
                       p=float((1 + (ns >= obs).sum()) / (len(ns) + 1)))
        print(f"forward model {nm}: gain {obs:+.4f}, shifted {np.median(ns):+.4f}, p={fwd[nm]['p']:.3f}  ({time.time()-t0:.0f}s)", flush=True)
    out["forward_model"] = fwd

    # ---- 4. stronger clutter filter: does band power pulse with the heartbeat?
    pb = rayleigh(tot("band_beat_h1"), tot("band_beat_h1_sq")); pbc = rayleigh(tot("band_ctrl_h1"), tot("band_ctrl_h1_sq"))
    rel = np.abs(tot("band_beat_h1")) / np.maximum(tot("band_mean"), 1e-30)
    relc = np.abs(tot("band_ctrl_h1")) / np.maximum(tot("band_mean"), 1e-30)
    b1, b2 = np.abs(mean_h("band_beat_h1", "first")) / mean_h("band_mean", "first"), np.abs(mean_h("band_beat_h1", "second")) / mean_h("band_mean", "second")
    far = valid & ~dil(vessels)
    out["strong_filter"] = dict(frac_p_lt_1e3_beat=float((pb[valid] < 1e-3).mean()), frac_p_lt_1e3_ctrl=float((pbc[valid] < 1e-3).mean()),
                                rel_pulsation_vessels=float(np.median(rel[vessels & valid])), rel_pulsation_far=float(np.median(rel[far])),
                                rel_pulsation_vessels_ctrl=float(np.median(relc[vessels & valid])),
                                halves_r=float(np.corrcoef(b1[valid], b2[valid])[0, 1]),
                                overlap_with_flow_pulsation_r=float(np.corrcoef(-np.log10(np.maximum(pb[valid], 1e-300)), -np.log10(np.maximum(p_beat[valid], 1e-300)))[0, 1]))
    print("strong filter:", out["strong_filter"], flush=True)

    # ---- 5. localization from tissue motion alone (held out): rank voxels by tissue pulse amplitude from one half,
    # score against the blood-derived maps from the other half. AUC vs the same target map at shifted locations.
    # Score: |heartbeat-locked tissue motion| after the cubic trend is removed (tis[...] above), 1 mm Gaussian smoothing.
    # Targets (from the other half's blood only): (a) pulsatile flow p < 1e-4; (b) vessels (flow >= 2 mm/s or bright, >= 2 mm^3).
    def vessel_map(h):
        vh = mean_h("vel_mean", h); fl = (np.abs(vh) >= 2.0) & valid
        ph = 10 * np.log10(np.maximum(mean_h("pd_mean", h), 1e-30)); br = ((ngf(ph, sig) - ngf(ph, sigb)) > 2.0) & valid
        lb, _ = label(fl | br); vv = np.bincount(lb.ravel()) * dy * dz * dx * 1e9; vv[0] = 0
        return np.isin(lb, np.nonzero(vv >= 2.0)[0]) & valid
    s1 = (1.0e-3 / dy, 1.0e-3 / dz, 1.0e-3 / dx)
    def ranks(score):
        r = np.zeros(shape); v = score[valid]; o = np.argsort(v, kind="stable"); rv = np.empty(len(v)); rv[o] = np.arange(1, len(v) + 1)
        r[valid] = rv; return r
    def auc(rk, M):
        n1 = int(M.sum()); n0 = int(valid.sum()) - n1
        return float((rk[M].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")
    def top_precision(rk, M, q=0.05):
        top = rk > (1 - q) * valid.sum(); return float((top & M).sum() / max(top.sum(), 1)), float(M.sum() / valid.sum())
    targets = {"pulsatile_flow": artery, "vessels": vessel_map}
    loc = {}; score_maps = {}
    for nm in ("beat", "ctrl"):
        for h in halves:
            sc = ngf(np.abs(tis[nm][h]), s1); rk = ranks(sc); score_maps[(nm, h)] = sc
            for tname, tf in targets.items():
                M = tf(other[h])
                if M.sum() < 10:
                    continue
                obs = auc(rk, M); null = []
                for iz, ix in shifts[:200]:
                    Ms = np.roll(M, (iz, ix), (1, 2)) & valid
                    if Ms.sum() >= 0.5 * M.sum():
                        null.append(auc(rk, Ms))
                null = np.array(null); prec, base = top_precision(rk, M)
                loc[f"{nm}/{tname}/score_{h}_target_{other[h]}"] = dict(
                    auc=obs, shifted_median=float(np.median(null)), shifted_q95=float(np.percentile(null, 95)),
                    p=float((1 + (null >= obs).sum()) / (len(null) + 1)), top5pct_precision=prec, base_rate=base, n_target_vox=int(M.sum()))
                print(f"localization {nm} {tname} (tissue {h} -> blood {other[h]}): AUC {obs:.3f}, shifted {np.median(null):.3f} "
                      f"[95% {np.percentile(null, 95):.3f}], p={loc[f'{nm}/{tname}/score_{h}_target_{other[h]}']['p']:.3f}, "
                      f"top-5% precision {prec:.3f} vs base {base:.3f}", flush=True)
    out["localization"] = loc
    (R / "summary.json").write_text(json.dumps(out, indent=1, default=float))

    # ---- projections + figure
    mip = lambda arr, ax: np.nanmax(np.where(valid, arr, np.nan), axis=ax)  # noqa: E731
    lp = lambda p: -np.log10(np.maximum(p, 1e-300))  # noqa: E731
    proj = dict(flow_puls_xz=mip(amp, 0), flow_ctrl_xz=mip(amp_c, 0), flow_mlogp_xz=mip(lp(p_beat), 0), flow_mlogp_yz=mip(lp(p_beat), 2),
                band_mlogp_xz=mip(lp(pb), 0), band_ctrl_mlogp_xz=mip(lp(pbc), 0), vessels_xz=vessels.any(0), vessels_yz=vessels.any(2),
                mean_flow_central=np.where(valid, tot("vel_mean") / (n["first"] + n["second"]), np.nan)[len(y) // 2], y_mm=y * 1e3, z_mm=z * 1e3, x_mm=x * 1e3)
    np.savez_compressed(R / "projections.npz", **{k: np.asarray(v, np.float32) for k, v in proj.items()})
    ext = [x[0] * 1e3, x[-1] * 1e3, z[-1] * 1e3, z[0] * 1e3]; ext_yz = [y[0] * 1e3, y[-1] * 1e3, z[-1] * 1e3, z[0] * 1e3]
    fig = plt.figure(figsize=(15, 13), dpi=150); gs = fig.add_gridspec(3, 4, hspace=0.5, wspace=0.6)
    panels = [((0, 0), proj["flow_mlogp_xz"], "A · Pulsatile flow, heartbeat\n(top view, max over elevation)", "magma", 0, 10, r"$-\log_{10} p$", ext, "vessels_xz"),
              ((0, 1), mip(lp(p_ctrl), 0), "B · Same analysis, control rhythm", "magma", 0, 10, r"$-\log_{10} p$", ext, "vessels_xz"),
              ((0, 2), proj["flow_mlogp_yz"], "C · Pulsatile flow, side view\n(max over lateral)", "magma", 0, 10, r"$-\log_{10} p$", ext_yz, "vessels_yz"),
              ((0, 3), proj["mean_flow_central"], "D · Mean flow along the beam,\ncentral plane", "RdBu_r", -6, 6, "mm/s", ext, None),
              ((1, 0), proj["band_mlogp_xz"], "E · Stronger clutter filter (SVD 96–180):\npower pulsation, heartbeat", "magma", 0, 10, r"$-\log_{10} p$", ext, "vessels_xz"),
              ((1, 1), proj["band_ctrl_mlogp_xz"], "F · Same, control rhythm", "magma", 0, 10, r"$-\log_{10} p$", ext, "vessels_xz")]
    for pos, img, ttl, cmap, lo, hi, unit, ex, outl in panels:
        ax = fig.add_subplot(gs[pos]); im = ax.imshow(img, cmap=cmap, vmin=lo, vmax=hi, extent=ex, aspect="auto")
        if outl:
            ax.contour(np.linspace(ex[0], ex[1], proj[outl].shape[1]), np.linspace(ex[3], ex[2], proj[outl].shape[0]),
                       proj[outl].astype(float), levels=[0.5], colors="white", linewidths=0.6)
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.outline.set_visible(False); cb.set_label(unit, color=MUTED, fontsize=8)
        ax.set_xlabel("elevation (mm)" if ex is ext_yz else "lateral (mm)"); ax.set_ylabel("depth (mm)"); title(ax, ttl)
    ax = fig.add_subplot(gs[1, 2]); rows = [(f"beat/arteries_from_{h}", f"heart\n{'1st' if h == 'first' else '2nd'}") for h in halves] + [(f"ctrl/arteries_from_{h}", f"control\n{'1st' if h == 'first' else '2nd'}") for h in halves]
    for i, (k, lab_) in enumerate(rows):
        r = power[k]; ax.bar(i, r["diff_um2"], 0.6, color=SERIES[0] if k.startswith("beat") else MUTED)
        ax.plot([i - 0.3, i + 0.3], [r["shifted_median"]] * 2, color=INK, lw=1.2)
        ax.text(i, max(r["diff_um2"], r["shifted_median"]), f"p={r['p']:.3f}", ha="center", va="bottom", fontsize=7, color=INK)
    ax.axhline(0, color=MUTED, lw=0.8); ax.set_xticks(range(len(rows)), [r[1] for r in rows], fontsize=7)
    ax.set_ylabel("tissue pulse power, pulsatile − far (µm²)"); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    title(ax, "G · Tissue pulses where blood pulses\n(line = shifted-map median)")
    ax = fig.add_subplot(gs[1, 3])
    for i, nm in enumerate(("beat", "ctrl")):
        r = fwd[nm]; ax.plot([i, i], [r["shifted_median"], r["shifted_q95"]], color=MUTED, lw=3, solid_capstyle="butt")
        ax.scatter([i], [r["heldout_r2_gain"]], color=SERIES[0] if nm == "beat" else MUTED, s=40, zorder=3)
        ax.text(i + 0.1, r["heldout_r2_gain"], f"p={r['p']:.3f}", fontsize=7, color=INK, va="center")
    ax.axhline(0, color=MUTED, lw=0.8); ax.set_xticks([0, 1], ["heartbeat", "control"]); ax.set_xlim(-0.5, 1.8)
    ax.set_ylabel("held-out R² gain"); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    title(ax, "H · Forward model, 3D vessels\n(bar = shifted maps median–95%)")
    ax = fig.add_subplot(gs[2, 0]); img = mip(np.mean([score_maps[("beat", h)] for h in halves], 0), 0)
    im = ax.imshow(img, cmap="magma", extent=ext, aspect="auto", vmin=np.nanpercentile(img, 2), vmax=np.nanpercentile(img, 98))
    ax.contour(np.linspace(ext[0], ext[1], vessels.shape[2]), np.linspace(ext[3], ext[2], vessels.shape[1]), vessels.any(0).astype(float),
               levels=[0.5], colors="white", linewidths=0.6)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.outline.set_visible(False); cb.set_label("µm", color=MUTED, fontsize=8)
    ax.set_xlabel("lateral (mm)"); ax.set_ylabel("depth (mm)"); title(ax, "I · Tissue pulse amplitude, trend removed\n(the localization score, max over elevation)")
    ax = fig.add_subplot(gs[2, 1:3]); keys = list(loc)
    for i, k in enumerate(keys):
        r = loc[k]; ax.plot([i, i], [r["shifted_median"], r["shifted_q95"]], color=MUTED, lw=3, solid_capstyle="butt")
        ax.scatter([i], [r["auc"]], color=SERIES[0] if k.startswith("beat") else MUTED, s=36, zorder=3)
        ax.text(i, max(r["auc"], r["shifted_q95"]) + 0.005, f"p={r['p']:.2f}", ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.axhline(0.5, color=MUTED, lw=0.8)
    lab_k = lambda k: ("heart" if k.startswith("beat") else "ctrl") + "\n" + ("flow" if "/pulsatile_flow/" in k else "vessels") + "\n" + k.split("score_")[1].split("_")[0][:3] + "→" + k.split("target_")[1][:3]  # noqa: E731
    ax.set_xticks(range(len(keys)), [lab_k(k) for k in keys], fontsize=6.5); ax.set_ylabel("AUC")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    title(ax, "J · Localization from tissue alone: tissue (one half) vs blood map (other half)\n(dot = AUC, bar = shifted target maps median–95%)")
    fig.text(0.07, 0.01, f"White outlines: 3D vessels (consistent flow or bubble brightness), projected. {sum(n.values())} recordings.",
             fontsize=8, color=MUTED)
    fig.savefig(R / "volume_3d.png", bbox_inches="tight", facecolor="white")
    print(f"done in {time.time()-t0:.0f}s -> {R}", flush=True)


if __name__ == "__main__":
    main()
