"""Per-recording heartbeat-rate local-motion maps and vessel tests (all 216 recordings).

Each recording is analysed on its own (no assumptions about the dead time between recordings): local motion relative
to that recording's own slice-wide pulse, at a heart rate chosen from within-recording fits. Inputs come from
scripts/build_bundle.py.

    python -I scripts/analyze_motion_maps.py --bundle work/bundle --features work/features --out results/motion_maps

Choices fixed before looking at the maps:
  * heart rate = peak of the mean within-recording R^2 curve;
  * recordings whose slice-mean motion exceeds median + 5 MAD are excluded;
  * vessel tests use a random-location null (same masks moved across the same map);
  * replication = the same tests on recordings 22-215, which were not used when the tests were designed.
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
from vsnc.plotting import GRID, INK, MUTED, SERIES, title  # noqa: E402
from vsnc.vessel_tests import TEST_KEYS, masks, run_tests, spatial_highpass  # noqa: E402

KEYS = TEST_KEYS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--features", required=True, help="folder with grid.npz and acq_config.json")
    ap.add_argument("--fc", type=float, default=None)
    ap.add_argument("--out", default="results/motion_maps")
    ap.add_argument("--sensitivity", default="1.05,1.10,1.15,1.25,1.40",
                    help="heart rates (Hz) at which to repeat the vessel tests, if their maps are in the bundle")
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

    comb, all_ = run_tests(rel[keep], M, z_mm, x_mm)
    early = keep & (acq <= 21)
    late = keep & (acq >= 22)
    _, rep = run_tests(rel[late], M, z_mm, x_mm)
    _, first = run_tests(rel[early], M, z_mm, x_mm)

    summary = dict(
        n_recordings=int(len(acq)), excluded_high_motion=acq[~keep].tolist(), n_used=int(keep.sum()),
        heart_rate=dict(fc_from_r2=fc_r2, fc_used=fc, bpm=round(60 * fc, 1)),
        bulk_motion_um=dict(median=float(np.median(bulk)), cutoff=float(np.median(bulk) + 5 * mad)),
        all_used=all_, replication_recordings_22_215=rep, recordings_0_21=first)
    (R / "summary.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(R / "maps.npz", mean=comb["mean"], z=comb["z"], blood=m["blood"],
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
                          ((1, 0), spatial_highpass(comb["mean"], z_mm, x_mm).real, "D · Panel C with broad pattern (>3 mm) removed")):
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
    fig.savefig(R / "motion_maps.png", bbox_inches="tight", facecolor="white")
    sens = {}
    for f in [float(v) for v in a.sensitivity.split(",") if v]:
        path = B / f"rel_fc{f:.2f}.npy"
        if not path.exists():
            continue
        rf = np.load(path)
        _, ta = run_tests(rf[keep], M, z_mm, x_mm); _, tr = run_tests(rf[late], M, z_mm, x_mm)
        pick = lambda T: {k: [round(T["highpass_3mm"]["observed"][k], 3),  # noqa: E731
                              round(T["highpass_3mm"]["p_one_sided_vs_random_location"][k], 3)] for k in KEYS}
        sens[f"{f:g}"] = {"all": pick(ta), "rep": pick(tr), "z": round(ta["median_repeatability_z"], 1)}
    (R / "heart_rate_sensitivity.json").write_text(json.dumps(sens, indent=1))
    print(json.dumps(dict(fc=fc, n_used=int(keep.sum())), indent=1))


if __name__ == "__main__":
    main()
