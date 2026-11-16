"""Per-recording (gap-free) heartbeat analysis, plus vessel tests and an optional SVD-cutoff sweep.

    python -I scripts/analyze_per_recording.py configs/prelim.toml --start 0 --stop 22 [--sweep]

Steps
  1. Heart rate: scan 0.9-1.7 Hz and pick the rate whose (trend + fc + 2fc) fit best explains the
     slice-mean motion *within* each recording (no gaps involved, and not chosen from the maps).
  2. Per recording: one-period sliding lock-in, relative to that recording's own global pulse.
  3. Combine recordings: mean relative map, per-pixel repeatability, split-half reliability.
  4. Vessel tests on the bubble map: in-phase motion on vessels, in a 1-2 mm ring around them,
     and the above/below "dipole", each against a random-rotation null.
  5. --sweep: repeat 2-4 for SVD tissue cutoffs 8/16/24/40 (blood-leakage test).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from scipy.ndimage import binary_dilation

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vsnc import per_recording as pr  # noqa: E402
from vsnc.io import load_config  # noqa: E402

INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})


def title(ax, s):
    ax.set_title(s, loc="left", color=INK, fontsize=10)


def masks(blood, z_mm, x_mm, pct=97.0, ring_mm=(1.0, 2.0), border=8):
    valid = np.zeros_like(blood, bool); valid[border:-border, border:-border] = True
    bdb = 10 * np.log10(np.maximum(blood, 1e-30) / blood.max())
    vessel = (bdb > np.percentile(bdb[valid], pct)) & valid
    dz, dx = z_mm[1] - z_mm[0], x_mm[1] - x_mm[0]

    def disk(r):
        rz, rx = int(round(r / dz)), int(round(r / dx))
        Z, X = np.ogrid[-rz:rz + 1, -rx:rx + 1]
        return (Z * dz) ** 2 + (X * dx) ** 2 <= r ** 2

    inner = binary_dilation(vessel, disk(ring_mm[0]))
    outer = binary_dilation(vessel, disk(ring_mm[1]))
    ring = outer & ~inner & valid
    rest = valid & ~outer
    return dict(valid=valid, vessel=vessel, ring=ring, rest=rest, inner=inner, dz=dz, dx=dx)


def vessel_stats(mean_map, M, dz):
    ip = mean_map.real
    zi, xi = np.nonzero(M["vessel"])
    off = int(round(1.0 / dz))                     # 1 mm above / below
    ok = (zi - off >= 0) & (zi + off < ip.shape[0])
    dip = ip[zi[ok] - off, xi[ok]] - ip[zi[ok] + off, xi[ok]]
    return dict(vessel_minus_rest=float(ip[M["vessel"]].mean() - ip[M["rest"]].mean()),
                ring_minus_rest=float(ip[M["ring"]].mean() - ip[M["rest"]].mean()),
                dipole_above_minus_below=float(dip.mean()))


def spatial_highpass(img, z_mm, x_mm, sigma_mm=3.0):
    """Remove spatial patterns broader than ~sigma_mm (Gaussian blur subtracted)."""
    from scipy.ndimage import gaussian_filter
    sz, sx = sigma_mm / (z_mm[1] - z_mm[0]), sigma_mm / (x_mm[1] - x_mm[0])
    return img - (gaussian_filter(img.real, (sz, sx)) + 1j * gaussian_filter(img.imag, (sz, sx)))


def shift_null(mean_map, M, n=300, min_mm=3.0, max_mm=12.0, seed=2):
    """Vessel statistics with the vessel/ring masks moved to random places on the same map.

    Keeps the real map (and any broad pattern in it) fixed and asks whether the *actual* vessel
    locations stand out compared with arbitrary locations of the same shape.
    """
    rng = np.random.default_rng(seed)
    dz = M["dz"]; dx = M.get("dx", 0.25)
    n0 = M["vessel"].sum()
    out = []
    while len(out) < n:
        sz = rng.uniform(-max_mm, max_mm); sx = rng.uniform(-max_mm, max_mm)
        if np.hypot(sz, sx) < min_mm:
            continue
        iz, ix = int(round(sz / dz)), int(round(sx / dx))
        ves = np.roll(M["vessel"], (iz, ix), (0, 1)) & M["valid"]
        if ves.sum() < 0.8 * n0:
            continue
        outer = np.roll(M["vessel"] | M["ring"] | M["inner"], (iz, ix), (0, 1))
        ring = np.roll(M["ring"], (iz, ix), (0, 1)) & M["valid"]
        out.append(vessel_stats(mean_map, dict(vessel=ves, ring=ring, rest=M["valid"] & ~outer), dz))
    return out


def run(loaders, z_mm, x_mm, fs, um, fc, M, smooth, n_perm=300):
    """loaders: one zero-argument function per recording returning {"tis_lag1": array} (loaded lazily)."""
    rels = []
    for load in loaders:
        d = pr.recording_displacement(load(), um, smooth)
        rels.append(pr.analyze_recording(d, z_mm, x_mm, fs, fc)["rel1"])
    rels = np.stack(rels).astype(np.complex64)
    comb = pr.combine(rels)
    obs = vessel_stats(comb["mean"], M, M["dz"])
    null = pr.random_rotation_null(rels, lambda m: vessel_stats(m, M, M["dz"]), n_perm)
    pvals = {k: float((np.sum([np.abs(n[k]) >= abs(obs[k]) for n in null]) + 1) / (len(null) + 1)) for k in obs}
    v = M["valid"]
    a, b = rels[0::2].mean(0)[v].real, rels[1::2].mean(0)[v].real
    split = float(np.corrcoef(a, b)[0, 1])
    hp = spatial_highpass(comb["mean"], z_mm, x_mm)
    obs_hp = vessel_stats(hp, M, M["dz"])
    sn_raw, sn_hp = shift_null(comb["mean"], M), shift_null(hp, M)

    def shift_p(o, nl):
        return {k: float((np.sum([n[k] >= o[k] if o[k] >= 0 else n[k] <= o[k] for n in nl]) + 1) / (len(nl) + 1))
                for k in o}

    spatial = dict(
        raw=dict(observed=obs, p_one_sided_vs_random_location=shift_p(obs, sn_raw),
                 null_2p5_97p5={k: [float(np.percentile([n[k] for n in sn_raw], q)) for q in (2.5, 97.5)] for k in obs}),
        highpass_3mm=dict(observed=obs_hp, p_one_sided_vs_random_location=shift_p(obs_hp, sn_hp),
                          null_2p5_97p5={k: [float(np.percentile([n[k] for n in sn_hp], q)) for q in (2.5, 97.5)] for k in obs_hp}))
    null_z = pr.random_rotation_null(rels, lambda m: float(np.median((np.abs(m) / (np.sqrt(np.mean(np.abs(rels - m) ** 2, 0)) / np.sqrt(len(rels)) + 1e-12))[v])), 50)
    return rels, comb, dict(pulse_locked_vs_random_rotation=dict(observed=obs, p_two_sided=pvals),
                            vessel_location_tests=spatial,
                            median_z_rotation_null_95=float(np.percentile(null_z, 95)),
                            split_half_r=split,
                            median_repeatability_z=float(np.median(comb["z"][v])),
                            frac_pixels_z_gt_2=float(np.mean(comb["z"][v] > 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=22)
    ap.add_argument("--sweep", action="store_true")
    a = ap.parse_args()
    conf = load_config(a.config)
    fdir = Path(conf["output"]["features_dir"])
    rdir = Path(conf["output"]["results_dir"]); rdir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((fdir / "acq_config.json").read_text())
    g = np.load(fdir / "grid.npz"); z_mm, x_mm = g["z_m"] * 1e3, g["x_m"] * 1e3
    fs = cfg["frame_rate_hz"]; um = cfg["speed_of_sound_m_s"] / (4 * np.pi * cfg["tx_freq_hz"]) * 1e6
    smooth = tuple(conf["motion"]["smooth_px"])
    ids = list(range(a.start, a.stop))
    tag = f"perrec_acq{ids[0]:02d}-{ids[-1]:02d}"

    def loader(i, key="tis_lag1", suffix=""):
        def load():
            z = np.load(fdir / f"acq{i:03d}{suffix}.npz")
            return {"tis_dphase": z["tis_dphase"]} if (key == "tis_lag1" and "tis_dphase" in z.files) else {"tis_lag1": z[key]}
        return load

    base = [loader(i) for i in ids]
    blood, bmode = 0, 0
    for i in ids:
        f = np.load(fdir / f"acq{i:03d}.npz")
        blood = blood + f["pd_blood"] / len(ids); bmode = bmode + f["bmode"] / len(ids)

    # 1. heart rate from within-recording global fits
    grid = np.round(np.arange(0.9, 1.701, 0.025), 3)
    r2 = []
    for load in base:
        d = pr.recording_displacement(load(), um, smooth)
        r2.append([pr.global_fit_r2(d, fs, fc_) for fc_ in grid])
    r2 = np.array(r2)
    r2m = r2.mean(0)
    fc = float(grid[np.argmax(r2m)])
    # null for R2: same fit at the same frequencies on time-reversed-and-shuffled recordings is not
    # meaningful for short records; report the curve shape instead
    M = masks(blood, z_mm, x_mm)

    # 2-4. main run (cutoff 24)
    rels, comb, stats = run(base, z_mm, x_mm, fs, um, fc, M, smooth)
    summary = dict(recordings=[ids[0], ids[-1]], heart_rate=dict(f_hz=fc, bpm=round(60 * fc, 1),
                   method="max mean within-recording R2 of trend + fc + 2fc fit to slice-mean motion"),
                   r2_curve=dict(f_hz=grid.tolist(), mean_r2=np.round(r2m, 4).tolist()),
                   cutoff_24=stats)

    # 5. sweep
    sweep = {}
    if a.sweep:
        for k in (8, 16, 24, 40):
            if k == 24:
                sweep[k] = stats; continue
            recs = [loader(i, f"tis_lag1_k{k}", "_sweep") for i in ids]
            _, _, sweep[k] = run(recs, z_mm, x_mm, fs, um, fc, M, smooth)
        summary["svd_cutoff_sweep"] = {str(k): v for k, v in sweep.items()}

    (rdir / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(rdir / f"{tag}_maps.npz", mean=comb["mean"], z=comb["z"], blood=blood, bmode=bmode,
                        x_mm=x_mm, z_mm=z_mm, fc=fc, vessel=M["vessel"], ring=M["ring"])
    print(json.dumps(summary, indent=1)[:4000])

    # ---------- figure ----------
    ext = [x_mm[0], x_mm[-1], z_mm[-1], z_mm[0]]
    fig = plt.figure(figsize=(14, 8.8), dpi=150)
    gsp = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.42)
    ax = fig.add_subplot(gsp[0, 0])
    for row in r2:
        ax.plot(grid, row, color=SERIES[0], lw=0.6, alpha=0.25)
    ax.plot(grid, r2m, color=INK, lw=2, label="mean of recordings")
    ax.axvline(fc, color=SERIES[1], lw=1.5); ax.text(fc + 0.01, ax.get_ylim()[1] * 0.97, f"{60 * fc:.0f} bpm", color=INK, fontsize=8, va="top")
    ax.set_xlabel("candidate heart rate (Hz)"); ax.set_ylabel("R² of pulse fit within a recording")
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=8)
    title(ax, "A · Heart rate from inside each recording")

    bdb = 10 * np.log10(np.maximum(blood, 1e-30) / blood.max())
    ax = fig.add_subplot(gsp[0, 1])
    ax.imshow(bdb, cmap="magma", vmin=-25, vmax=0, extent=ext)
    ax.contour(x_mm, z_mm, M["vessel"], levels=[0.5], colors="white", linewidths=0.6)
    ax.contour(x_mm, z_mm, M["ring"], levels=[0.5], colors="#86b6ef", linewidths=0.5)
    ax.set_xlabel("lateral (mm)"); ax.set_ylabel("depth (mm)"); title(ax, "B · Bubble power; vessels (white), 1–2 mm ring (blue)")

    lim = np.percentile(np.abs(comb["mean"].real[M["valid"]]), 98)
    ax = fig.add_subplot(gsp[0, 2])
    im = ax.imshow(comb["mean"].real, cmap="RdBu_r", vmin=-lim, vmax=lim, extent=ext)
    ax.contour(x_mm, z_mm, M["vessel"], levels=[0.5], colors="black", linewidths=0.6)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.outline.set_visible(False)
    cb.set_label("µm, in step with global pulse", color=MUTED, fontsize=8)
    ax.set_xlabel("lateral (mm)"); ax.set_ylabel("depth (mm)"); title(ax, f"C · Local motion at HR, mean of {len(ids)} recordings")

    ax = fig.add_subplot(gsp[1, 0])
    im = ax.imshow(comb["z"], cmap="viridis", vmin=0, vmax=4, extent=ext)
    ax.contour(x_mm, z_mm, M["vessel"], levels=[0.5], colors="white", linewidths=0.6)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.outline.set_visible(False)
    cb.set_label("repeatability (std. errors)", color=MUTED, fontsize=8)
    ax.set_xlabel("lateral (mm)"); ax.set_ylabel("depth (mm)"); title(ax, "D · How repeatable each pixel is")

    ax = fig.add_subplot(gsp[1, 1])
    half_a = rels[0::2].mean(0).real; half_b = rels[1::2].mean(0).real
    v = M["valid"]
    sel = np.random.default_rng(0).choice(v.sum(), 4000, replace=False)
    ax.plot(half_a[v][sel], half_b[v][sel], ls="", marker="o", ms=2, alpha=0.3, color=SERIES[0])
    ax.axhline(0, color=GRID, lw=0.8); ax.axvline(0, color=GRID, lw=0.8)
    ax.set_xlabel("even recordings (µm)"); ax.set_ylabel("odd recordings (µm)")
    title(ax, f"E · Split-half agreement: r = {stats['split_half_r']:.2f}")

    ax = fig.add_subplot(gsp[1, 2])
    keys = ["vessel_minus_rest", "ring_minus_rest", "dipole_above_minus_below"]
    labels = ["on vessels", "1–2 mm ring", "above − below"]
    for j, (lev, c, lab) in enumerate((("raw", SERIES[0], "as measured"), ("highpass_3mm", SERIES[2], "broad pattern removed"))):
        T_ = stats["vessel_location_tests"][lev]
        xs = np.arange(3) + (j - 0.5) * 0.3
        ax.bar(xs, [T_["observed"][k] for k in keys], width=0.28, color=c, label=lab)
        for xi, k in zip(xs, keys):
            lo, hi = T_["null_2p5_97p5"][k]
            ax.plot([xi, xi], [lo, hi], color=INK, lw=1.5)
            ax.plot([xi - 0.06, xi + 0.06], [lo, lo], color=INK, lw=1.5); ax.plot([xi - 0.06, xi + 0.06], [hi, hi], color=INK, lw=1.5)
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xticks(range(3), labels); ax.set_ylabel("in-step motion difference vs. elsewhere (µm)")
    ax.legend(frameon=False, fontsize=8, loc="upper right"); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    title(ax, "F · Vessel tests; black = 95% range at random locations")
    fig.savefig(rdir / f"{tag}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    if sweep:
        ks = sorted(sweep)
        fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), dpi=150)
        for ax, k_, lab in zip(axs, ("vessel_minus_rest", "ring_minus_rest", "dipole_above_minus_below"),
                               ("On vessels − elsewhere", "1–2 mm ring − elsewhere", "Above − below vessels")):
            for c, lev, ll in ((SERIES[0], "raw", "as measured"), (SERIES[2], "highpass_3mm", "broad pattern removed")):
                obs_ = [sweep[k]["vessel_location_tests"][lev]["observed"][k_] for k in ks]
                lo = [sweep[k]["vessel_location_tests"][lev]["null_2p5_97p5"][k_][0] for k in ks]
                hi = [sweep[k]["vessel_location_tests"][lev]["null_2p5_97p5"][k_][1] for k in ks]
                ax.fill_between(ks, lo, hi, color=c, alpha=0.12, lw=0)
                ax.plot(ks, obs_, color=c, lw=2, marker="o", ms=6, label=ll)
            ax.axhline(0, color=MUTED, lw=1); ax.set_xticks(ks)
            ax.set_xlabel("SVD components kept as tissue"); ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
            title(ax, lab)
        axs[0].set_ylabel("in-step motion difference (µm)")
        axs[0].legend(frameon=False, fontsize=8)
        fig.suptitle("Blood-leakage test: shaded = 95% range at random locations", x=0.01, ha="left", color=INK, fontsize=10)
        fig.savefig(rdir / f"{tag}_svd_sweep.png", bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
