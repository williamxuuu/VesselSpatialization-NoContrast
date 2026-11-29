"""Pulsatile (arterial) flow from the heartbeat-locked bubble signal, and tissue-motion tests against it.

Input: work/blood/blood_###.npz from scripts/extract_blood.py (heartbeat-locked blood power and velocity per pixel),
plus the heartbeat-locked tissue motion (work/bundle).

1. Pulsatile flow: per pixel, how strongly the axial blood velocity swings with the heartbeat. Significance per pixel
   and per vessel with a Rayleigh test across recordings (a consistent phase across recordings is what a real
   heartbeat effect produces; random phases are what noise produces). A 0.6 s control rhythm is run through everything.
2. Artery map = pixels whose blood velocity pulses significantly (p < 1e-4), weighted by pulsation amplitude.
   It is always built from one half of the recordings and tested against tissue motion from the other half, so the
   two can't share noise.
3. Tests against the artery map: (a) does tissue pulse more strongly where blood pulses? (b) the forward model
   (vsnc/forward.py); (c) the motion-only source scan. Each against shifted artery maps.

    python -I scripts/analyze_arterial_flow.py --blood work/blood --bundle work/bundle --features work/features --out results/arterial_flow
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from scipy.ndimage import gaussian_filter

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vsnc import plotting as A  # noqa: E402
from vsnc.vessel_tests import TEST_KEYS, run_tests  # noqa: E402
from vsnc import forward as FW  # noqa: E402

INK, MUTED, GRID, SERIES = A.INK, A.MUTED, A.GRID, A.SERIES


def rayleigh(c):
    """c: (n_recordings, ...) complex. Returns |mean|, p-value for a consistent phase across recordings."""
    s = c.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        R = np.abs(s) ** 2 / (np.abs(c) ** 2).sum(0)
    return np.abs(c.mean(0)), np.exp(-np.nan_to_num(R))


def main():
    ap = argparse.ArgumentParser()
    for k in ("--blood", "--bundle", "--features"):
        ap.add_argument(k, required=True)
    ap.add_argument("--out", default="results/arterial_flow"); ap.add_argument("--n-null", type=int, default=200)
    ap.add_argument("--p-artery", type=float, default=1e-4)
    a = ap.parse_args()
    Bl, B, F, R = Path(a.blood), Path(a.bundle), Path(a.features), Path(a.out); R.mkdir(parents=True, exist_ok=True)
    g = np.load(F / "grid.npz"); z, x = g["z_m"] * 1e3, g["x_m"] * 1e3
    m = np.load(B / "meta.npz"); bm = np.load(B / "beatlocked_meta.npz"); acq = m["acq"]
    bulk = m["bulk_um"]; mad = np.median(np.abs(bulk - np.median(bulk))) * 1.4826
    keep = bulk <= np.median(bulk) + 5 * mad
    kk = np.nonzero(keep)[0]; H = {"first": kk[acq[kk] < 108], "second": kk[acq[kk] >= 108]}
    V = FW.major_vessels(m["blood"], z, x); valid = V["valid"]
    dz, dx = V["dz"], V["dx"]
    far_of = lambda M: valid & ~FW.dilate(M, 2.0, dz, dx)  # noqa: E731

    keys = [f"{rh}_{q}_{s}" for rh in ("beat", "ctrl") for q in ("p24", "p48", "pfast", "vel") for s in ("mean", "h1")]
    D = {k: [] for k in keys}
    for i in acq:
        f = np.load(Bl / f"blood_{int(i):03d}.npz")
        for k in keys:
            D[k].append(f[k])
    D = {k: np.stack(v) for k, v in D.items()}
    # vessels: consistent flow in both halves of the session, plus bright bubble blobs
    FV = FW.flow_vessels(D["beat_vel_mean"][H["first"]].mean(0), D["beat_vel_mean"][H["second"]].mean(0), V, z, x)
    out = dict(n_recordings=int(keep.sum()), vessels=FV["info"])

    # ---- 1. per-vessel pulsation
    per = []
    for vi, c in enumerate(FV["comps"]):
        row = dict(vessel=vi + 1, **FV["info"][vi])
        for q in ("vel", "pfast", "p48", "p24"):
            for rh in ("beat", "ctrl"):
                cc = D[f"{rh}_{q}_h1"][kk][:, c].mean(1); mu = D[f"{rh}_{q}_mean"][kk][:, c].mean(1)
                amp, p = rayleigh(cc)
                row[f"{q}_{rh}"] = dict(amp=float(amp), p=float(p), mean=float(mu.mean()), phase_deg=float(np.degrees(np.angle(cc.sum()))))
            row[f"{q}_halves_p"] = [float(rayleigh(D[f"beat_{q}_h1"][H[h]][:, c].mean(1))[1]) for h in H]
            row[f"{q}_halves_amp"] = [float(rayleigh(D[f"beat_{q}_h1"][H[h]][:, c].mean(1))[0]) for h in H]
        row["pulsatile"] = bool(row["vel_beat"]["p"] < 1e-4 and max(row["vel_halves_p"]) < 0.01)
        per.append(row)
    out["per_vessel"] = per

    # ---- pixel maps
    amp, pmap = rayleigh(D["beat_vel_h1"][kk]); ampc, pmapc = rayleigh(D["ctrl_vel_h1"][kk])
    meanv = D["beat_vel_mean"][kk].mean(0)
    half_amp = {h: rayleigh(D["beat_vel_h1"][ii])[0] for h, ii in H.items()}
    half_ampc = {h: rayleigh(D["ctrl_vel_h1"][ii])[0] for h, ii in H.items()}
    out["pixels"] = dict(frac_p_lt_1e3_beat=float((pmap[valid] < 1e-3).mean()), frac_p_lt_1e3_ctrl=float((pmapc[valid] < 1e-3).mean()),
                         halves_r_beat=float(np.corrcoef(half_amp["first"][valid], half_amp["second"][valid])[0, 1]),
                         halves_r_ctrl=float(np.corrcoef(half_ampc["first"][valid], half_ampc["second"][valid])[0, 1]))

    def artery_map(ii):
        ah, ph = rayleigh(D["beat_vel_h1"][ii])
        return np.where((ph < a.p_artery) & valid, gaussian_filter(ah, (0.5 / dz, 0.5 / dx)), 0.0)

    Amap = {h: artery_map(ii) for h, ii in H.items()}
    out["artery_map"] = dict(coverage={h: float((Amap[h] > 0)[valid].mean()) for h in H},
                             halves_r=float(np.corrcoef(Amap["first"][valid], Amap["second"][valid])[0, 1]))

    # ---- tissue motion maps (in-step part, and complex with smooth trend removed)
    K = FW.kernels(dz, dx); Pfull = FW.poly_basis(z, x); P = Pfull[valid]; Q, _ = np.linalg.qr(P)
    tis, tisc = {}, {}
    for name in ("beat", "ctrl"):
        X = np.load(B / f"beatlocked_{name}.npy", mmap_mode="r")[:, 0]
        ref = np.mean(bm[f"{name}_g1"][keep]); Xr = np.asarray(X) * (np.conj(ref) / abs(ref))
        tis[name] = {h: Xr[ii].mean(0).real for h, ii in H.items()}
        tisc[name] = {}
        for h, ii in H.items():
            y = Xr[ii].mean(0)[valid]; y = y - Q @ (Q.T @ y); o = np.zeros(valid.shape, complex); o[valid] = y; tisc[name][h] = o

    rng = np.random.default_rng(5); SH = []
    while len(SH) < 1000:
        sz, sx = rng.uniform(-12, 12, 2)
        if np.hypot(sz, sx) >= 3:
            SH.append((int(round(sz / dz)), int(round(sx / dx))))
    other = {"first": "second", "second": "first"}

    # ---- 3a. tissue pulse power where blood pulses (cross-half product: unbiased by noise)
    power = {}
    for name in ("beat", "ctrl"):
        pw = np.real(tisc[name]["first"] * np.conj(tisc[name]["second"]))
        for h in H:
            M = (Amap[h] > 0) & valid
            d = float(pw[M].mean() - pw[far_of(M)].mean()); nd = []
            for iz, ix in SH[:500]:
                Ms = np.roll(M, (iz, ix), (0, 1)) & valid
                if Ms.sum() >= 0.5 * M.sum():
                    nd.append(pw[Ms].mean() - pw[far_of(Ms)].mean())
            nd = np.array(nd)
            power[f"{name}/arteries_from_{h}"] = dict(diff_um2=d, shifted_median=float(np.median(nd)), p=float((1 + (nd >= d).sum()) / (len(nd) + 1)))
            print(f"tissue pulse power, artery region minus far ({name}, arteries from {h} half): {d:+.3f} um^2, shifted {np.median(nd):+.3f}, p={power[f'{name}/arteries_from_{h}']['p']:.3f}")
    out["tissue_pulse_power"] = power

    # ---- 3b. forward model with the artery map as sources (map from the training half, scored on the other half)
    fwd = {}
    for label, Ls in (("all_kernels", FW.KERNEL_L_MM), ("near_field_le_2mm", (0.5, 1.0, 2.0))):
        Ks = {k: v for k, v in K.items() if k[1] in Ls}
        for name in ("beat", "ctrl"):
            def score(shift=(0, 0)):
                r = []
                for tr in H:
                    S = np.roll(Amap[tr], shift, (0, 1)) * valid
                    r.append(FW.heldout_gain(FW.design(S, Ks, valid), P, tis[name][tr][valid], tis[name][other[tr]][valid], Ls))
                return 0.5 * (r[0][0] + r[1][0]), [c for _, c in r]
            obs, ch = score()
            ns = np.array([score(s)[0] for s in SH[:a.n_null]])
            fwd[f"{label}/{name}"] = dict(heldout_r2_gain=obs, kernels_chosen=ch, shifted_median=float(np.median(ns)),
                                          shifted_q95=float(np.percentile(ns, 95)), p=float((1 + (ns >= obs).sum()) / (len(ns) + 1)))
            print(f"forward {label} {name}: gain {obs:+.4f}, shifted {np.median(ns):+.4f}, p={fwd[f'{label}/{name}']['p']:.3f}")
    out["forward_arteries"] = fwd

    # ---- 3c. motion-only source scan vs artery mask from the other half (both signs reported)
    sub = np.zeros_like(valid); sub[::2, ::2] = True; vs = valid & sub
    inv = {}
    for name in ("beat", "ctrl"):
        for tr in H:
            cand, sc = FW.matched_filter_map(tis[name][other[tr]], K[("mono", 4.0)], Pfull, vs); ci, cj = cand[:, 0], cand[:, 1]
            M = (Amap[tr] > 0) & valid; Fm = far_of(M)
            for sign in (+1, -1):
                au = FW.auc(sign * sc, M[ci, cj], Fm[ci, cj]); na = []
                for iz, ix in SH:
                    Ms = np.roll(M, (iz, ix), (0, 1)) & valid
                    if Ms.sum() >= 0.5 * M.sum():
                        na.append(FW.auc(sign * sc, Ms[ci, cj], far_of(Ms)[ci, cj]))
                na = np.array(na)
                inv[f"{name}/arteries_from_{tr}/sign{sign:+d}"] = dict(auc=au, shifted_median=float(np.median(na)), p=float((1 + (na >= au).sum()) / (len(na) + 1)))
                print(f"inverse {name} arteries from {tr} sign {sign:+d}: AUC {au:.2f}, shifted {np.median(na):.2f}, p={inv[f'{name}/arteries_from_{tr}/sign{sign:+d}']['p']:.3f}")
    out["inverse_arteries"] = inv
    (R / "summary.json").write_text(json.dumps(out, indent=1, default=float))

    # ---- figure
    ext = [x[0], x[-1], z[-1], z[0]]
    fig = plt.figure(figsize=(14, 8.8), dpi=150); gs = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.42)

    def panel(pos, img, ttl, cmap, vmin, vmax, unit):
        ax = fig.add_subplot(gs[pos]); im = ax.imshow(np.where(valid, img, np.nan), cmap=cmap, vmin=vmin, vmax=vmax, extent=ext)
        col = "white" if cmap != "RdBu_r" else INK
        for c in FV["comps"]:
            ax.contour(x, z, c, levels=[0.5], colors=col, linewidths=0.8)
        for k, v in enumerate(FV["info"], 1):
            ax.text(v["x_mm"] + (1.0 if v["x_mm"] < 12 else -3.2), v["z_mm"] - 1.0, str(k), color=col, fontsize=8, fontweight="bold")
        cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.outline.set_visible(False); cb.set_label(unit, color=MUTED, fontsize=8)
        ax.set_xlabel("lateral (mm)"); ax.set_ylabel("depth (mm)"); A.title(ax, ttl); return ax

    panel((0, 0), amp, "A · Flow pulsation locked to the heartbeat", "magma", 0, 2.5, "mm/s")
    panel((0, 1), ampc, "B · Same analysis, control rhythm (0.6 s)", "magma", 0, 2.5, "mm/s")
    panel((0, 2), meanv, "C · Mean blood flow along the beam (direction)", "RdBu_r", -6, 6, "mm/s")

    ax = fig.add_subplot(gs[1, 0]); xs = np.arange(1, len(per) + 1)
    ax.bar(xs - 0.2, [r["vel_halves_amp"][0] for r in per], 0.38, color=SERIES[0], label="heartbeat, 1st half")
    ax.bar(xs + 0.2, [r["vel_halves_amp"][1] for r in per], 0.38, color=SERIES[1], label="heartbeat, 2nd half")
    ax.scatter(xs, [r["vel_ctrl"]["amp"] for r in per], color=INK, s=12, zorder=3, label="control rhythm")
    top = max(max(r["vel_halves_amp"]) for r in per)
    for xi, r in zip(xs, per):
        ax.text(xi, max(r["vel_halves_amp"]) + 0.04 * top, f"p={r['vel_beat']['p']:.0e}", ha="center", fontsize=6.5,
                color=INK, rotation=90, va="bottom", fontweight="bold" if r["pulsatile"] else "normal")
    ax.set_xticks(xs); ax.set_xlabel("vessel # (bold p: pulsatile)"); ax.set_ylabel("flow pulsation (mm/s)"); ax.set_ylim(0, top * 1.6)
    ax.legend(frameon=False, fontsize=7, loc="upper right"); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    A.title(ax, "D · Flow pulsation per vessel")

    ax = fig.add_subplot(gs[1, 1]); rows = [("beat/arteries_from_first", "heart\nA"), ("beat/arteries_from_second", "heart\nB"),
                                           ("ctrl/arteries_from_first", "control\nA"), ("ctrl/arteries_from_second", "control\nB")]
    for i, (k, lab) in enumerate(rows):
        r = power[k]
        ax.bar(i, r["diff_um2"], 0.6, color=SERIES[0] if k.startswith("beat") else MUTED)
        ax.plot([i - 0.3, i + 0.3], [r["shifted_median"]] * 2, color=INK, lw=1.2)
        ax.text(i, max(r["diff_um2"], r["shifted_median"]) + 0.02, f"p={r['p']:.3f}", ha="center", fontsize=7, color=INK)
    ax.axhline(0, color=MUTED, lw=0.8); ax.set_xticks(range(4), [r[1] for r in rows], fontsize=7)
    ax.set_ylabel("tissue pulse power, arteries − far (µm²)"); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    A.title(ax, "E · Tissue pulses more where blood pulses\n(A/B: artery map from 1st/2nd half; line = shifted median)")

    ax = fig.add_subplot(gs[1, 2]); rows = [("all_kernels/beat", "heartbeat"), ("near_field_le_2mm/beat", "heartbeat,\nnear field"), ("all_kernels/ctrl", "control\nrhythm")]
    for i, (k, lab) in enumerate(rows):
        r = fwd[k]
        ax.plot([i, i], [r["shifted_median"], r["shifted_q95"]], color=MUTED, lw=3, solid_capstyle="butt")
        ax.scatter([i], [r["heldout_r2_gain"]], color=SERIES[0] if "beat" in k else MUTED, s=40, zorder=3)
        ax.text(i + 0.12, r["heldout_r2_gain"], f"p={r['p']:.3f}", fontsize=7, color=INK, va="center")
    ax.axhline(0, color=MUTED, lw=0.8); ax.set_xticks(range(3), [r[1] for r in rows]); ax.set_xlim(-0.5, 2.7)
    ax.set_ylabel("held-out R² gain over smooth trend"); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    A.title(ax, "F · Forward model, arteries as sources\n(dot; bar = shifted maps median–95%)")
    fig.text(0.07, 0.005, "Outlines in A–C: vessels detected by consistent blood flow (same direction, \u2265 2 mm/s in both halves of the "
             "session) or by bubble brightness. 209 recordings; control = identical analysis with a 0.6 s rhythm.", fontsize=8, color=MUTED)
    fig.savefig(R / "arterial_flow.png", bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
