"""Full-dataset (216 recordings) per-recording analysis from the staged bundle.

Inputs (from scripts/stage_per_recording.py + bundling): meta.npz, rel_fc{f}.npy, grid.npz, acq_config.json.

    python -I scripts/analyze_full.py --bundle work/perrec_bundle --features work/features --fc 1.10 --out results/full

Pre-registered choices (set before looking at full-data maps):
  * heart rate = peak of the mean within-recording R^2 curve;
  * exclude recordings whose slice-mean motion RMS exceeds median + 5 MAD;
  * the three vessel tests and their random-location null are exactly those used for recordings 0-21;
  * replication = the same tests on recordings 22-215 only (never seen in the 0-21 analysis).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vsnc import per_recording as pr  # noqa: E402
from vsnc.vessel_tests import masks, shift_null, spatial_highpass, vessel_stats  # noqa: E402

INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
KEYS = ("vessel_minus_rest", "ring_minus_rest", "dipole_above_minus_below")


def title(ax, s):
    ax.set_title(s, loc="left", color=INK, fontsize=10)


def tests(rels, M, z_mm, x_mm, n_null=300):
    comb = pr.combine(rels)
    out = {}
    for lev, img in (("raw", comb["mean"]), ("highpass_3mm", spatial_highpass(comb["mean"], z_mm, x_mm))):
        obs = vessel_stats(img, M, M["dz"])
        nl = shift_null(img, M, n_null)
        p = {k: float((np.sum([(n[k] >= obs[k]) if obs[k] >= 0 else (n[k] <= obs[k]) for n in nl]) + 1) / (len(nl) + 1))
             for k in obs}
        out[lev] = dict(observed=obs, p_one_sided_vs_random_location=p,
                        null_2p5_97p5={k: [float(np.percentile([n[k] for n in nl], q)) for q in (2.5, 97.5)] for k in obs})
    v = M["valid"]
    out["split_half_even_odd_r"] = float(np.corrcoef(rels[0::2].mean(0)[v].real, rels[1::2].mean(0)[v].real)[0, 1])
    h = len(rels) // 2
    out["split_half_first_second_r"] = float(np.corrcoef(rels[:h].mean(0)[v].real, rels[h:].mean(0)[v].real)[0, 1])
    out["median_repeatability_z"] = float(np.median(comb["z"][v]))
    nz = pr.random_rotation_null(rels, lambda m: float(np.median((np.abs(m) / (np.sqrt(np.mean(np.abs(rels - m) ** 2, 0))
                                                                                 / np.sqrt(len(rels)) + 1e-12))[v])), 30)
    out["median_z_rotation_null_95"] = float(np.percentile(nz, 95))
    return comb, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--features", required=True, help="folder with grid.npz and acq_config.json")
    ap.add_argument("--fc", type=float, default=None)
    ap.add_argument("--out", default="results/full")
    a = ap.parse_args()
    B, F, R = Path(a.bundle), Path(a.features), Path(a.out)
    R.mkdir(parents=True, exist_ok=True)
    g = np.load(F / "grid.npz"); z_mm, x_mm = g["z_m"] * 1e3, g["x_m"] * 1e3
    m = np.load(B / "meta.npz")
    acq, bulk = m["acq"], m["bulk_um"]
    r2m = m["r2"].mean(0)
    fc_r2 = float(m["r2_grid"][np.argmax(r2m)])
    fc = a.fc if a.fc is not None else fc_r2
    mad = np.median(np.abs(bulk - np.median(bulk))) * 1.4826
    keep = bulk <= np.median(bulk) + 5 * mad
    rel = np.load(B / f"rel_fc{fc:.2f}.npy")
    M = masks(m["blood"], z_mm, x_mm)

    comb, all_ = tests(rel[keep], M, z_mm, x_mm)
    early = keep & (acq <= 21)
    late = keep & (acq >= 22)
    _, rep = tests(rel[late], M, z_mm, x_mm)
    _, first = tests(rel[early], M, z_mm, x_mm)

    summary = dict(
        n_recordings=int(len(acq)), excluded_high_motion=acq[~keep].tolist(), n_used=int(keep.sum()),
        heart_rate=dict(fc_from_r2=fc_r2, fc_used=fc, bpm=round(60 * fc, 1)),
        bulk_motion_um=dict(median=float(np.median(bulk)), cutoff=float(np.median(bulk) + 5 * mad)),
        all_used=all_, replication_recordings_22_215=rep, recordings_0_21=first)
    (R / f"full_fc{fc:.2f}_summary.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(R / f"full_fc{fc:.2f}_maps.npz", mean=comb["mean"], z=comb["z"], blood=m["blood"],
                        bmode=m["bmode"], vessel=M["vessel"], ring=M["ring"], x_mm=x_mm, z_mm=z_mm)

    # ---------- figure ----------
    ext = [x_mm[0], x_mm[-1], z_mm[-1], z_mm[0]]
    fig = plt.figure(figsize=(14, 8.8), dpi=150)
    gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.42)
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(m["r2_grid"], r2m, color=INK, lw=2)
    ax.axvline(fc, color=SERIES[1], lw=1.5)
    ax.text(fc + 0.01, r2m.min(), f" {60 * fc:.0f} bpm", color=INK, fontsize=8, va="bottom")
    ax.set_xlabel("candidate heart rate (Hz)"); ax.set_ylabel("mean R² of pulse fit within a recording")
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    title(ax, f"A · Heart rate, {len(acq)} recordings")

    bdb = 10 * np.log10(np.maximum(m["blood"], 1e-30) / m["blood"].max())
    ax = fig.add_subplot(gs[0, 1])
    ax.imshow(bdb, cmap="magma", vmin=-25, vmax=0, extent=ext)
    ax.contour(x_mm, z_mm, M["vessel"], levels=[0.5], colors="white", linewidths=0.6)
    ax.contour(x_mm, z_mm, M["ring"], levels=[0.5], colors="#86b6ef", linewidths=0.5)
    ax.set_xlabel("lateral (mm)"); ax.set_ylabel("depth (mm)"); title(ax, "B · Bubble power (~4 min); vessels, ring")

    lim = np.percentile(np.abs(comb["mean"].real[M["valid"]]), 98)
    for pos, img, ttl in (((0, 2), comb["mean"].real, f"C · Local motion at HR, mean of {int(keep.sum())}"),
                          ((1, 0), spatial_highpass(comb["mean"], z_mm, x_mm).real, "D · Same, broad pattern (>3 mm) removed")):
        ax = fig.add_subplot(gs[pos])
        l_ = lim if pos == (0, 2) else np.percentile(np.abs(img[M["valid"]]), 98)
        im = ax.imshow(img, cmap="RdBu_r", vmin=-l_, vmax=l_, extent=ext)
        ax.contour(x_mm, z_mm, M["vessel"], levels=[0.5], colors="black", linewidths=0.6)
        cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.outline.set_visible(False)
        cb.set_label("µm, in step with global pulse", color=MUTED, fontsize=8)
        ax.set_xlabel("lateral (mm)"); ax.set_ylabel("depth (mm)"); title(ax, ttl)

    ax = fig.add_subplot(gs[1, 1])
    im = ax.imshow(comb["z"], cmap="viridis", vmin=0, vmax=10, extent=ext)
    ax.contour(x_mm, z_mm, M["vessel"], levels=[0.5], colors="white", linewidths=0.6)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.outline.set_visible(False)
    cb.set_label("repeatability (std. errors)", color=MUTED, fontsize=8)
    ax.set_xlabel("lateral (mm)"); ax.set_ylabel("depth (mm)")
    title(ax, f"E · Repeatability (split-half r = {all_['split_half_first_second_r']:.2f})")

    ax = fig.add_subplot(gs[1, 2])
    labels = ["on vessels", "1–2 mm ring", "above − below"]
    sets = (("0–21 (first look)", first, SERIES[3]), ("22–215 (replication)", rep, SERIES[0]))
    for j, (lab, T_, c) in enumerate(sets):
        xs = np.arange(3) + (j - 0.5) * 0.32
        T2 = T_["highpass_3mm"]
        ax.bar(xs, [T2["observed"][k] for k in KEYS], width=0.3, color=c, label=lab)
        for xi, k in zip(xs, KEYS):
            lo, hi = T2["null_2p5_97p5"][k]
            ax.plot([xi, xi], [lo, hi], color=INK, lw=1.5)
            ax.plot([xi - 0.06, xi + 0.06], [lo, lo], color=INK, lw=1.5)
            ax.plot([xi - 0.06, xi + 0.06], [hi, hi], color=INK, lw=1.5)
    ax.axhline(0, color=MUTED, lw=1); ax.set_xticks(range(3), labels)
    ax.set_ylabel("difference vs. elsewhere (µm), broad pattern removed")
    ax.legend(frameon=False, fontsize=8); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    title(ax, "F · Vessel tests; black = 95% range at random places")
    fig.savefig(R / f"full_fc{fc:.2f}.png", bbox_inches="tight", facecolor="white")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
