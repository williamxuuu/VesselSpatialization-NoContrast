"""Forward-model test: do the vessels explain the heartbeat tissue-motion map?
Then the inverse: from motion alone, does a source scan light up the vessels?

Uses the heartbeat-locked local-motion coefficients. Held-out design: fit on the first half of
the recordings in time, score on the second half, and vice versa. Every score is compared with the same
procedure run on vessel maps moved to wrong places, and the whole thing is repeated on a 0.6 s control rhythm.

    python -I scripts/analyze_forward_model.py --bundle work/bundle --features work/features --blood work/blood

Vessel map: with --blood, vessels are detected by consistent blood flow or by bubble brightness (vsnc.forward.flow_vessels)
and every vessel pixel is a source of equal strength. Without --blood (or with --vessels bright), only bright bubble blobs
are used, weighted by their brightness excess.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
from scipy.signal import fftconvolve

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vsnc import plotting as A  # noqa: E402
from vsnc.vessel_tests import TEST_KEYS, run_tests  # noqa: E402
from vsnc import forward as FW  # noqa: E402

INK, MUTED, GRID, SERIES = A.INK, A.MUTED, A.GRID, A.SERIES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True); ap.add_argument("--features", required=True)
    ap.add_argument("--out", default="results/forward_model"); ap.add_argument("--n-null", type=int, default=200)
    ap.add_argument("--blood", help="work/blood folder; enables the flow-based vessel map")
    ap.add_argument("--vessels", choices=["flow", "bright"], default="flow")
    a = ap.parse_args()
    B, F, R = Path(a.bundle), Path(a.features), Path(a.out); R.mkdir(parents=True, exist_ok=True)
    g = np.load(F / "grid.npz"); z, x = g["z_m"] * 1e3, g["x_m"] * 1e3
    m = np.load(B / "meta.npz"); bm = np.load(B / "beatlocked_meta.npz"); acq = m["acq"]
    bulk = m["bulk_um"]; mad = np.median(np.abs(bulk - np.median(bulk))) * 1.4826
    keep = bulk <= np.median(bulk) + 5 * mad
    idx = np.nonzero(keep)[0]; halves = {"first": idx[acq[idx] < 108], "second": idx[acq[idx] >= 108]}

    V = FW.major_vessels(m["blood"], z, x); valid = V["valid"]
    vessel_map = "brightness"
    if a.blood and a.vessels == "flow":
        vm = np.stack([np.load(Path(a.blood) / f"blood_{int(i):03d}.npz")["beat_vel_mean"] for i in acq])
        FV = FW.flow_vessels(vm[halves["first"]].mean(0), vm[halves["second"]].mean(0), V, z, x)
        V = dict(V, comps=FV["comps"], major=FV["mask"], info=FV["info"], S=FV["mask"].astype(float))
        vessel_map = "flow + brightness"
    K = FW.kernels(V["dz"], V["dx"]); Pfull = FW.poly_basis(z, x); P = Pfull[valid]
    nulls = FW.Nulls(V, z, x)
    maps = {}
    for name in ("beat", "ctrl"):
        X = np.load(B / f"beatlocked_{name}.npy", mmap_mode="r")[:, 0]
        ref = np.mean(bm[f"{name}_g1"][keep])
        Xr = np.asarray(X) * (np.conj(ref) / abs(ref))
        maps[name] = {h: Xr[ii].mean(0).real for h, ii in halves.items()} | {"all": Xr[keep].mean(0).real}
    out = dict(n_recordings=int(keep.sum()), vessel_map=vessel_map, vessels=V["info"])

    # ---- forward test
    fwd = {}
    for model, Ls in (("all_kernels", FW.KERNEL_L_MM), ("near_field_le_2mm", (0.5, 1.0, 2.0))):
        Ksub = {k: v for k, v in K.items() if k[1] in Ls}
        for name in ("beat", "ctrl"):
            y1, y2 = maps[name]["first"][valid], maps[name]["second"][valid]

            def score(S, detail=False):
                D = FW.design(S, Ksub, valid)
                g1, c1 = FW.heldout_gain(D, P, y1, y2, Ls); g2, c2 = FW.heldout_gain(D, P, y2, y1, Ls)
                return (0.5 * (g1 + g2), [c1, c2]) if detail else 0.5 * (g1 + g2)

            t = time.time(); obs, choice = score(V["S"], True)
            ns = np.array([score(nulls.shift()) for _ in range(a.n_null)])
            nc = np.array([score(nulls.scramble()) for _ in range(a.n_null)])
            fwd[f"{model}/{name}"] = dict(heldout_r2_gain=obs, kernels_chosen=choice,
                                          shifted=dict(median=float(np.median(ns)), q95=float(np.percentile(ns, 95)),
                                                       p=float((1 + (ns >= obs).sum()) / (len(ns) + 1))),
                                          scrambled=dict(median=float(np.median(nc)), q95=float(np.percentile(nc, 95)),
                                                         p=float((1 + (nc >= obs).sum()) / (len(nc) + 1))))
            r = fwd[f"{model}/{name}"]
            print(f"{model:18s} {name}: gain {obs:+.4f} | shifted med {r['shifted']['median']:+.4f} p={r['shifted']['p']:.3f}"
                  f" | scrambled med {r['scrambled']['median']:+.4f} p={r['scrambled']['p']:.3f}  ({time.time()-t:.0f}s)")
    out["forward"] = fwd

    # ---- per-vessel pulse amplitudes (drag kernel at the scale chosen above)
    Lm = fwd["all_kernels/beat"]["kernels_chosen"][0]["L_drag"]
    per = {}
    for name in ("beat", "ctrl"):
        per[name] = {}
        for h in ("first", "second"):
            cols = [fftconvolve(np.where(c, V["S"], 0), K[("mono", Lm)], mode="same")[valid] / np.where(c, V["S"], 0).sum()
                    for c in V["comps"]]
            coef = np.linalg.lstsq(np.column_stack([P] + cols), maps[name][h][valid], rcond=None)[0]
            per[name][h] = coef[-len(cols):].tolist()
        per[name]["r_first_second"] = float(np.corrcoef(per[name]["first"], per[name]["second"])[0, 1])
    out["per_vessel_um"] = per | {"L_drag_mm": Lm}
    print("per-vessel first/second r: beat %.2f ctrl %.2f" % (per["beat"]["r_first_second"], per["ctrl"]["r_first_second"]))

    # held-out test of the per-vessel model (one free amplitude per vessel) against shifted vessel sets
    def r2(Am, y, c):
        res = y - Am @ c; d = y - y.mean(); return 1 - res @ res / (d @ d)

    def pv_gain(comps, name):
        Am = np.column_stack([P] + [fftconvolve(c.astype(float), K[("mono", Lm)], mode="same")[valid] for c in comps]); g = []
        for tr, te in (("first", "second"), ("second", "first")):
            c = np.linalg.lstsq(Am, maps[name][tr][valid], rcond=None)[0]; c0 = np.linalg.lstsq(P, maps[name][tr][valid], rcond=None)[0]
            g.append(r2(Am, maps[name][te][valid], c) - r2(P, maps[name][te][valid], c0))
        return float(np.mean(g))

    rng_pv = np.random.default_rng(21); pv = {}
    for name in ("beat", "ctrl"):
        obs = pv_gain(V["comps"], name); ns = []
        while len(ns) < 300:
            sz, sx = rng_pv.uniform(-12, 12, 2)
            if np.hypot(sz, sx) < 3:
                continue
            sh = (int(round(sz / V["dz"])), int(round(sx / V["dx"])))
            cs = [np.roll(c, sh, (0, 1)) & valid for c in V["comps"]]
            if sum(c.sum() for c in cs) >= 0.8 * sum(c.sum() for c in V["comps"]):
                ns.append(pv_gain(cs, name))
        ns = np.array(ns)
        pv[name] = dict(heldout_r2_gain=obs, shifted_median=float(np.median(ns)), shifted_q95=float(np.percentile(ns, 95)),
                        p=float((1 + (ns >= obs).sum()) / (len(ns) + 1)))
        print(f"per-vessel model {name}: gain {obs:+.4f}, shifted {np.median(ns):+.4f}, p={pv[name]['p']:.3f}")
    out["per_vessel_model_heldout"] = pv

    # ---- inverse: motion-only source scan
    sub = np.zeros_like(valid); sub[::2, ::2] = True; vs = valid & sub
    near = FW.dilate(V["major"], 2.0, V["dz"], V["dx"])
    rng = np.random.default_rng(11)
    shifted_masks = []
    while len(shifted_masks) < 1000:
        sz, sx = rng.uniform(-12, 12, 2)
        if np.hypot(sz, sx) < 3:
            continue
        iz, ix = int(round(sz / V["dz"])), int(round(sx / V["dx"]))
        Ms = np.roll(V["major"], (iz, ix), (0, 1)) & valid
        if Ms.sum() >= 0.8 * V["major"].sum():
            shifted_masks.append((Ms, np.roll(near, (iz, ix), (0, 1)) & valid))

    def ratio_from(ymap):
        Ld = fwd["all_kernels/beat"]["kernels_chosen"][0]["L_expansion"]
        Aa = np.column_stack([P, fftconvolve(V["S"], K[("mono", Lm)], mode="same")[valid],
                              fftconvolve(V["S"], K[("dip", Ld)], mode="same")[valid]])
        c = np.linalg.lstsq(Aa, ymap[valid], rcond=None)[0]; return Ld, float(c[-1] / c[-2])

    inv = {}; show = None
    for name in ("beat", "ctrl"):
        for tr, te in (("first", "second"), ("second", "first"), ("all", "all")):
            Ld, ratio = ratio_from(maps["beat"][tr])          # kernel shape always from heartbeat training data
            Kc = K[("mono", Lm)] + ratio * K[("dip", Ld)]
            cand, sc = FW.matched_filter_map(maps[name][te], Kc, Pfull, vs)
            pos = V["major"][cand[:, 0], cand[:, 1]]; neg = ~near[cand[:, 0], cand[:, 1]]
            au = FW.auc(sc, pos, neg)
            na = np.array([FW.auc(sc, Ms[cand[:, 0], cand[:, 1]], ~Ns[cand[:, 0], cand[:, 1]]) for Ms, Ns in shifted_masks])
            inv[f"{name}/{te}"] = dict(kernel_from=tr, auc_major_vs_far=au, shifted_median=float(np.median(na)),
                                       shifted_q95=float(np.percentile(na, 95)), p=float((1 + (na >= au).sum()) / (len(na) + 1)))
            print(f"inverse {name} scored on {te} (kernel from {tr}): AUC {au:.2f}, shifted median {np.median(na):.2f}, p={inv[f'{name}/{te}']['p']:.3f}")
            if name == "beat" and te == "all":
                show = (cand, sc)
    out["inverse_matched_filter"] = inv
    (R / "summary.json").write_text(json.dumps(out, indent=1, default=float))

    # ---- figure
    ext = [x[0], x[-1], z[-1], z[0]]
    fig = plt.figure(figsize=(14, 8.8), dpi=150); gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.42)

    def outline(ax, color):
        ax.contour(x, z, V["major"], levels=[0.5], colors=color, linewidths=0.8)

    bdb = 10 * np.log10(np.maximum(m["blood"], 1e-30) / m["blood"].max())
    ax = fig.add_subplot(gs[0, 0]); ax.imshow(bdb, cmap="magma", vmin=-25, vmax=0, extent=ext); outline(ax, "white")
    for k, v in enumerate(V["info"], 1):
        ax.text(v["x_mm"] + (1.0 if v["x_mm"] < 12 else -3.2), v["z_mm"] - 1.0, str(k), color="white", fontsize=9, fontweight="bold")
    ax.set_xlabel("lateral (mm)"); ax.set_ylabel("depth (mm)")
    A.title(ax, f"A · Bubble power; {len(V['info'])} vessels\n(outlines: {vessel_map})")

    Qf, _ = np.linalg.qr(P)
    meas = np.full(valid.shape, np.nan); yv = maps["beat"]["all"][valid]; meas[valid] = yv - Qf @ (Qf.T @ yv)
    Ld = fwd["all_kernels/beat"]["kernels_chosen"][0]["L_expansion"]
    Dm = fftconvolve(V["S"], K[("mono", Lm)], mode="same")[valid]; Dd = fftconvolve(V["S"], K[("dip", Ld)], mode="same")[valid]
    Aa = np.column_stack([P, Dm, Dd]); c = np.linalg.lstsq(Aa, yv, rcond=None)[0]
    pred = np.full(valid.shape, np.nan); pv = Dm * c[-2] + Dd * c[-1]; pred[valid] = pv - Qf @ (Qf.T @ pv)
    lim = np.nanpercentile(np.abs(meas), 98)
    for pos_, img, ttl in (((0, 1), meas, "B · Measured heartbeat motion (smooth trend removed)"),
                           ((0, 2), pred, "C · Predicted from the vessel map alone")):
        ax = fig.add_subplot(gs[pos_]); im = ax.imshow(img, cmap="RdBu_r", vmin=-lim, vmax=lim, extent=ext); outline(ax, "black")
        cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.outline.set_visible(False); cb.set_label("µm in step with pulse", color=MUTED, fontsize=8)
        ax.set_xlabel("lateral (mm)"); ax.set_ylabel("depth (mm)"); A.title(ax, ttl)

    ax = fig.add_subplot(gs[1, 0])
    rows = [("all_kernels/beat", "heartbeat"), ("near_field_le_2mm/beat", "heartbeat,\nnear-field only"), ("all_kernels/ctrl", "control\nrhythm")]
    for i, (k, lab_) in enumerate(rows):
        r = fwd[k]
        ax.plot([i - 0.12, i - 0.12], [r["shifted"]["median"], r["shifted"]["q95"]], color=MUTED, lw=3, solid_capstyle="butt")
        ax.plot([i + 0.12, i + 0.12], [r["scrambled"]["median"], r["scrambled"]["q95"]], color=GRID, lw=3, solid_capstyle="butt")
        ax.scatter([i], [r["heldout_r2_gain"]], color=SERIES[0] if "beat" in k else MUTED, s=40, zorder=3)
        ax.text(i + 0.2, r["heldout_r2_gain"], f"p={r['shifted']['p']:.2f} / {r['scrambled']['p']:.2f}", fontsize=7, color=INK, va="center")
    ax.axhline(0, color=MUTED, lw=0.8); ax.set_xticks(range(3), [r[1] for r in rows]); ax.set_xlim(-0.5, 2.9)
    ax.set_ylabel("held-out R² gain over smooth trend"); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    A.title(ax, "D · Forward test (dot) vs wrong-place maps\n(dark: shifted, light: scrambled; median–95%)")

    ax = fig.add_subplot(gs[1, 1]); nv = len(V["info"]); xs = np.arange(1, nv + 1)
    ax.bar(xs - 0.2, per["beat"]["first"], 0.38, color=SERIES[0], label="heartbeat, 1st half")
    ax.bar(xs + 0.2, per["beat"]["second"], 0.38, color=SERIES[1], label="heartbeat, 2nd half")
    ax.scatter(np.r_[xs - 0.2, xs + 0.2], per["ctrl"]["first"] + per["ctrl"]["second"], color=INK, s=10, zorder=3, label="control rhythm")
    ax.axhline(0, color=MUTED, lw=0.8); ax.set_xticks(xs); ax.set_xlabel("vessel # (panel A)"); ax.set_ylabel("pulse amplitude (µm at vessel)")
    ax.legend(frameon=False, fontsize=7); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    A.title(ax, f"E · Per-vessel pulse (halves r={per['beat']['r_first_second']:.2f};\n"
                f"held-out vs shifted vessel sets p={pv['beat']['p']:.2f})")

    ax = fig.add_subplot(gs[1, 2]); cand, sc = show
    smap = np.full(valid.shape, np.nan); smap[cand[:, 0], cand[:, 1]] = sc
    from scipy.interpolate import griddata
    gz, gx = np.meshgrid(np.arange(len(z)), np.arange(len(x)), indexing="ij")
    smap = griddata(cand, sc, (gz, gx), method="linear"); smap[~valid] = np.nan
    l2 = np.nanpercentile(np.abs(smap), 98)
    im = ax.imshow(smap, cmap="RdBu_r", vmin=-l2, vmax=l2, extent=ext); outline(ax, "black")
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.outline.set_visible(False); cb.set_label("source score", color=MUTED, fontsize=8)
    r = inv["beat/all"]
    ax.set_xlabel("lateral (mm)"); ax.set_ylabel("depth (mm)")
    A.title(ax, f"F · Sources from motion alone\nAUC {r['auc_major_vs_far']:.2f} vs shifted {r['shifted_median']:.2f} (p={r['p']:.2f})")
    fig.savefig(R / "forward_model.png", bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
