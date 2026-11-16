"""Beat-locked (retrospectively gated) analysis: figure + summary from the staged bundle.

Inputs: global_lag1.npz (whole-slice motion per recording), beatlocked_{beat,ctrl}.npy and beatlocked_meta.npz
(from work/beat_locked.py on the machine holding the features), meta.npz (bubble map, motion QC), grid.npz.

    python -I scripts/analyze_beatlocked.py --bundle work/perrec_bundle --features work/features --out results/beatlocked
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_full as A  # noqa: E402
from vsnc.beat_phase import deep_velocity, gated_phase  # noqa: E402
from vsnc.vessel_tests import masks  # noqa: E402

INK, MUTED, GRID = A.INK, A.MUTED, A.GRID
SERIES = A.SERIES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True); ap.add_argument("--features", required=True)
    ap.add_argument("--out", default="results/beatlocked"); ap.add_argument("--gap-ms", type=float, default=75.0)
    a = ap.parse_args()
    B, F, R = Path(a.bundle), Path(a.features), Path(a.out); R.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((F / "acq_config.json").read_text()); fs = cfg["frame_rate_hz"]
    um = cfg["speed_of_sound_m_s"] / (4 * np.pi * cfg["tx_freq_hz"]) * 1e6
    g = np.load(F / "grid.npz"); z_mm, x_mm = g["z_m"] * 1e3, g["x_m"] * 1e3
    m = np.load(B / "meta.npz"); acq, bulk = m["acq"], m["bulk_um"]
    mad = np.median(np.abs(bulk - np.median(bulk))) * 1.4826; keep = bulk <= np.median(bulk) + 5 * mad
    G = np.load(B / "global_lag1.npz"); v = deep_velocity(G["chan_lag1"], um, fs)
    ph = gated_phase(v, fs, gap_s=a.gap_ms / 1e3)
    d = np.concatenate([np.zeros((len(v), 1)), np.cumsum(v / fs, 1)], 1)
    d = d - np.linspace(0, 1, d.shape[1])[None] * (d[:, -1:] - d[:, :1]); d -= d.mean(1, keepdims=True)
    bm = np.load(B / "beatlocked_meta.npz"); M = masks(m["blood"], z_mm, x_mm)
    maps, stats = {}, {}
    for name in ("beat", "ctrl"):
        X = np.load(B / f"beatlocked_{name}.npy")[:, 0]
        ref = np.mean(bm[f"{name}_g1"][keep]); X = X * (np.conj(ref) / abs(ref))
        comb, T = A.tests(X[keep], M, z_mm, x_mm, 300)
        _, Rp = A.tests(X[keep & (acq >= 22)], M, z_mm, x_mm, 300)
        maps[name] = comb; stats[name] = dict(all=T, replication_22_215=Rp,
                                              global_phase_locking=float(abs(np.mean(bm[f"{name}_g1"][keep] / np.abs(bm[f"{name}_g1"][keep])))))
    t = ph["detected"]; rec = np.floor(t / (d.shape[1] / fs + a.gap_ms / 1e3)).astype(int)
    dI = np.diff(t); same = rec[1:] == rec[:-1]; ok = dI < 1.5 * ph["T"]
    summary = dict(gap_ms=a.gap_ms, heart_period_s=ph["T"], bpm=60 / ph["T"], beats_detected=ph["n_detected"],
                   beats_inferred=ph["n_inferred"], ibi_within_median=float(np.median(dI[same & ok])),
                   ibi_across_join_median=float(np.median(dI[~same & ok])), excluded=acq[~keep].tolist(), **stats)
    (R / "beatlocked_summary.json").write_text(json.dumps(summary, indent=1, default=float))

    bins = np.linspace(0, 1, 41); c = (bins[:-1] + bins[1:]) / 2
    tf = ph["starts"][:, None] + np.arange(d.shape[1])[None] / fs; phc = (tf / 0.6) % 1
    def binned(p):
        return np.array([np.nanmean(d[(p >= lo) & (p < hi)]) for lo, hi in zip(bins[:-1], bins[1:])])
    fig = plt.figure(figsize=(14, 8.8), dpi=150); gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.42)
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(c, binned(ph["phase"]), color=SERIES[0], lw=2, label="tracked heartbeat")
    ax.plot(c, binned(phc), color=SERIES[1], lw=2, label="fake 0.6 s rhythm")
    ax.set_xlabel("phase (0 = sharp systolic drop)"); ax.set_ylabel("whole-slice displacement (µm)")
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=8)
    A.title(ax, f"A · Beat-locked pulse, {ph['n_detected']} beats + {ph['n_inferred']} inferred")
    ax = fig.add_subplot(gs[0, 1])
    bb = np.arange(0.45, 1.3, 0.025)
    ax.hist(dI[~same & ok], bins=bb, color=SERIES[0], alpha=0.85, label="across a join")
    ax.hist(dI[same & ok], bins=bb, color=SERIES[2], alpha=0.85, label="inside a recording")
    ax.set_xlabel("interval between detected beats (s)"); ax.set_ylabel("count")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=8)
    A.title(ax, f"B · Beat intervals ({60 / ph['T']:.0f} bpm), gap {a.gap_ms:.0f} ms")
    ext = [x_mm[0], x_mm[-1], z_mm[-1], z_mm[0]]
    lim = np.percentile(np.abs(maps["beat"]["mean"].real[M["valid"]]), 98)
    for pos, nm, ttl in (((0, 2), "beat", "C · Local motion locked to heartbeat"), ((1, 0), "ctrl", "D · Same, locked to fake 0.6 s rhythm")):
        ax = fig.add_subplot(gs[pos])
        im = ax.imshow(maps[nm]["mean"].real, cmap="RdBu_r", vmin=-lim, vmax=lim, extent=ext)
        ax.contour(x_mm, z_mm, M["vessel"], levels=[0.5], colors="black", linewidths=0.6)
        cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.outline.set_visible(False)
        cb.set_label("µm, in step with the pulse", color=MUTED, fontsize=8)
        ax.set_xlabel("lateral (mm)"); ax.set_ylabel("depth (mm)"); A.title(ax, ttl)
    ax = fig.add_subplot(gs[1, 1])
    zb, zc = maps["beat"]["z"][M["valid"]], maps["ctrl"]["z"][M["valid"]]
    zz = np.linspace(0, 15, 61)
    ax.hist(zb, bins=zz, color=SERIES[0], alpha=0.85, label=f"heartbeat (median {np.median(zb):.1f})")
    ax.hist(zc, bins=zz, color=SERIES[1], alpha=0.85, label=f"fake rhythm (median {np.median(zc):.1f})")
    ax.set_xlabel("repeatability across recordings (std. errors)"); ax.set_ylabel("pixels")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=8)
    A.title(ax, "E · Is each pixel's motion locked?")
    ax = fig.add_subplot(gs[1, 2])
    labels = ["on vessels", "1–2 mm ring", "above − below"]
    for j, (nm, c_) in enumerate((("beat", SERIES[0]), ("ctrl", SERIES[1]))):
        T2 = stats[nm]["replication_22_215"]["highpass_3mm"]; xs = np.arange(3) + (j - 0.5) * 0.32
        ax.bar(xs, [T2["observed"][k] for k in A.KEYS], width=0.3, color=c_, label={"beat": "heartbeat", "ctrl": "fake rhythm"}[nm])
        for xi, k in zip(xs, A.KEYS):
            lo, hi = T2["null_2p5_97p5"][k]
            ax.plot([xi, xi], [lo, hi], color=INK, lw=1.5)
    ax.axhline(0, color=MUTED, lw=1); ax.set_xticks(range(3), labels)
    ax.set_ylabel("difference vs. elsewhere (µm)"); ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    A.title(ax, "F · Vessel tests, recordings 22–215")
    fig.savefig(R / "beatlocked.png", bbox_inches="tight", facecolor="white")
    print(json.dumps({k: summary[k] for k in ("bpm", "beats_detected", "beats_inferred", "ibi_within_median", "ibi_across_join_median")}))


if __name__ == "__main__":
    main()
