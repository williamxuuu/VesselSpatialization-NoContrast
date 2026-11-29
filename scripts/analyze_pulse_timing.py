"""Pulse-timing maps from the beat-locked coefficients (heartbeat-locked local motion).

Each recording's beat-locked local-motion coefficient is rotated so the whole-slice pulse is real.
The real part = motion in step with the pulse ; the imaginary part = motion a quarter cycle
ahead of it, which for small delays equals 2*pi*f*tau*A: a pixel that pulses EARLIER than the slice
average (tau > 0) has a positive imaginary part. Converted to ms with the slice-average pulse amplitude A.

    python -I scripts/analyze_pulse_timing.py --bundle work/bundle --features work/features --out results/pulse_timing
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
from vsnc import plotting as A  # noqa: E402
from vsnc.vessel_tests import TEST_KEYS, run_tests  # noqa: E402
from vsnc.vessel_tests import masks, spatial_highpass  # noqa: E402

INK, MUTED, GRID, SERIES = A.INK, A.MUTED, A.GRID, A.SERIES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True); ap.add_argument("--features", required=True)
    ap.add_argument("--out", default="results/pulse_timing"); ap.add_argument("--period-s", type=float, default=0.80)
    a = ap.parse_args()
    B, F, R = Path(a.bundle), Path(a.features), Path(a.out); R.mkdir(parents=True, exist_ok=True)
    g = np.load(F / "grid.npz"); z_mm, x_mm = g["z_m"] * 1e3, g["x_m"] * 1e3
    m = np.load(B / "meta.npz"); acq, bulk = m["acq"], m["bulk_um"]
    mad = np.median(np.abs(bulk - np.median(bulk))) * 1.4826; keep = bulk <= np.median(bulk) + 5 * mad
    bm = np.load(B / "beatlocked_meta.npz"); M = masks(m["blood"], z_mm, x_mm); v = M["valid"]
    f0 = 1.0 / a.period_s
    out, maps, beat_scale = {}, {}, {}
    for name in ("beat", "ctrl"):
        X = np.load(B / f"beatlocked_{name}.npy")
        res = {}
        for h in (1, 2):
            ref = np.mean(bm[f"{name}_g{h}"][keep])
            Xh = X[:, h - 1] * (np.conj(ref) / abs(ref))
            Q = -1j * Xh                       # real part of Q = imaginary part of Xh = timing component
            comb, T = run_tests(Q[keep], M, z_mm, x_mm, 300)
            _, Rp = run_tests(Q[keep & (acq >= 22)], M, z_mm, x_mm, 300)
            ms_per_um = 1e3 / (2 * np.pi * h * f0 * abs(ref))
            if name == "beat":
                beat_scale[h] = ms_per_um
            else:                               # the control rhythm has ~no global pulse: use the heartbeat's scale
                ms_per_um = beat_scale[h]
            half = len(Q[keep]) // 2
            r_half = float(np.corrcoef(Q[keep][:half].mean(0)[v].real, Q[keep][half:].mean(0)[v].real)[0, 1])
            res[f"h{h}"] = dict(global_amp_um=float(abs(ref)), ms_per_um=float(ms_per_um), split_half_first_second_r=r_half,
                                all=T, replication_22_215=Rp)
            maps[(name, h)] = comb["mean"].real * ms_per_um   # ms lead
        out[name] = res
    (R / "summary.json").write_text(json.dumps(out, indent=1, default=float))
    for name in ("beat", "ctrl"):
        for h in ("h1", "h2"):
            r = out[name][h]; hp = r["replication_22_215"]["highpass_3mm"]
            print(f"{name} {h}: |global| {r['global_amp_um']:.2f} um, 1 um = {r['ms_per_um']:.1f} ms, split-half r {r['split_half_first_second_r']:.2f}",
                  {k: (round(hp['observed'][k] * r['ms_per_um'], 1), round(hp['p_one_sided_vs_random_location'][k], 3)) for k in TEST_KEYS})
    # figure
    ext = [x_mm[0], x_mm[-1], z_mm[-1], z_mm[0]]
    fig = plt.figure(figsize=(14, 8.8), dpi=150); gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.42)
    bdb = 10 * np.log10(np.maximum(m["blood"], 1e-30) / m["blood"].max())
    ax = fig.add_subplot(gs[0, 0]); ax.imshow(bdb, cmap="magma", vmin=-25, vmax=0, extent=ext)
    ax.contour(x_mm, z_mm, M["vessel"], levels=[0.5], colors="white", linewidths=0.6)
    ax.set_xlabel("lateral (mm)"); ax.set_ylabel("depth (mm)"); A.title(ax, "A · Bubble power; vessels")
    for pos, key, ttl in (((0, 1), ("beat", 1), "B · Pulse lead, heartbeat (fundamental)"),
                          ((0, 2), ("beat", 2), "C · Pulse lead, heartbeat (2nd harmonic)"),
                          ((1, 0), ("ctrl", 1), "D · Same estimator, control rhythm (0.6 s)")):
        img = maps[key]; lim = np.percentile(np.abs(maps[("beat", key[1])][v]), 98)
        ax = fig.add_subplot(gs[pos]); im = ax.imshow(img, cmap="PuOr_r", vmin=-lim, vmax=lim, extent=ext)
        ax.contour(x_mm, z_mm, M["vessel"], levels=[0.5], colors="black", linewidths=0.6)
        cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.outline.set_visible(False)
        cb.set_label("ms earlier than slice average (approx.)", color=MUTED, fontsize=8)
        ax.set_xlabel("lateral (mm)"); ax.set_ylabel("depth (mm)"); A.title(ax, ttl)
    hpimg = spatial_highpass(maps[("beat", 2)].astype(complex), z_mm, x_mm).real
    ax = fig.add_subplot(gs[1, 1]); lim = np.percentile(np.abs(hpimg[v]), 98)
    im = ax.imshow(hpimg, cmap="PuOr_r", vmin=-lim, vmax=lim, extent=ext)
    ax.contour(x_mm, z_mm, M["vessel"], levels=[0.5], colors="black", linewidths=0.6)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.outline.set_visible(False); cb.set_label("ms", color=MUTED, fontsize=8)
    ax.set_xlabel("lateral (mm)"); ax.set_ylabel("depth (mm)"); A.title(ax, "E · C with broad pattern (>3 mm) removed")
    ax = fig.add_subplot(gs[1, 2])
    for j, (h, c_) in enumerate((("h1", SERIES[0]), ("h2", SERIES[2]))):
        r = out["beat"][h]; T2 = r["replication_22_215"]["highpass_3mm"]; s = r["ms_per_um"]
        xs = np.arange(3) + (j - 0.5) * 0.32
        ax.bar(xs, [T2["observed"][k] * s for k in TEST_KEYS], width=0.3, color=c_, label={"h1": "fundamental", "h2": "2nd harmonic"}[h])
        for xi, k in zip(xs, TEST_KEYS):
            lo, hi = T2["null_2p5_97p5"][k]; ax.plot([xi, xi], [lo * s, hi * s], color=INK, lw=1.5)
    ax.axhline(0, color=MUTED, lw=1); ax.set_xticks(range(3), ["on vessels", "1–2 mm ring", "above − below"])
    ax.set_ylabel("lead vs. elsewhere (ms)"); ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True); A.title(ax, "F · Timing tests, recordings 22–215")
    fig.savefig(R / "pulse_timing.png", bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
