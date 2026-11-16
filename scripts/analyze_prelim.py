"""Preliminary heartbeat-feasibility analysis.

Q1. Is there a heartbeat in the tissue signal ULM discards?  (global trace, spectrum, beat-folded waveform)
Q2. Does heartbeat-locked local tissue motion line up with where the bubbles (vessels) are?
    (per-pixel pulsatility map vs. the SVD blood/bubble power map, with an off-harmonic control)

    python -I scripts/analyze_prelim.py configs/prelim.toml
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vsnc import cardiac, stitch  # noqa: E402
from vsnc.io import load_config  # noqa: E402

INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})


def title(ax, s):
    ax.set_title(s, loc="left", color=INK, fontsize=10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--start", type=int, default=None, help="first acquisition (inclusive)")
    ap.add_argument("--stop", type=int, default=None, help="last acquisition (exclusive)")
    ap.add_argument("--gap-mode", default="capped", choices=["estimated", "capped", "fixed"])
    ap.add_argument("--cap-ms", type=float, default=100.0)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    conf = load_config(a.config)
    fdir = Path(conf["output"]["features_dir"])
    rdir = Path(conf["output"]["results_dir"]); rdir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((fdir / "acq_config.json").read_text())
    g = np.load(fdir / "grid.npz")
    z_mm, x_mm = g["z_m"] * 1e3, g["x_m"] * 1e3
    fs = cfg["frame_rate_hz"]
    um_per_rad = cfg["speed_of_sound_m_s"] / (4 * np.pi * cfg["tx_freq_hz"]) * 1e6

    want = None if a.start is None else set(range(a.start, a.stop))
    feats = stitch.load_features(fdir, want)
    acqs = [int(f["acq"]) for f in feats]
    assert acqs == list(range(acqs[0], acqs[0] + len(acqs))), f"need consecutive acquisitions, got {acqs}"
    edges = feats[0]["band_edges"]
    band_mm = [(cfg["start_depth_m"] + (e0 + e1) / 2 / cfg["sampling_rate_hz"] * cfg["speed_of_sound_m_s"] / 2) * 1e3
               for e0, e1 in zip(edges[:-1], edges[1:])]

    # ---------- Q1: global heartbeat ----------
    cap = a.cap_ms / 1e3 * fs + 1
    tag = a.tag or f"acq{acqs[0]:02d}-{acqs[-1]:02d}_{a.gap_mode}"
    seps = [stitch.boundary_separation(feats[k - 1], feats[k])["lag_frames"] for k in range(1, len(feats))]
    fixed = float(np.median([s_ for s_ in seps if s_ <= cap])) if seps else 1.0

    def hr_for(mode):
        fi, di, _ = stitch.global_displacement(feats, um_per_rad, mode, cap, fixed)
        h = cardiac.highpass(stitch.to_uniform(fi, di), fs, 0.4)
        ff, pp = cardiac.psd(h, fs)
        return cardiac.heart_rate(ff, pp[:, 2:].mean(1))

    sensitivity = {m: {k: round(v, 3) for k, v in hr_for(m).items()} for m in ("estimated", "capped", "fixed")}
    fidx, disp, bounds = stitch.global_displacement(feats, um_per_rad, a.gap_mode, cap, fixed)
    dg = stitch.to_uniform(fidx, disp)                 # (T, B)
    T = dg.shape[0]
    t = np.arange(T) / fs
    hp = cardiac.highpass(dg, fs, 0.4)
    f, p = cardiac.psd(hp, fs)
    deep = slice(2, None)
    p_deep = p[:, deep].mean(1)
    hr = cardiac.heart_rate(f, p_deep)
    from scipy.signal import find_peaks
    band = (f >= 0.3) & (f <= 5)
    pk, _ = find_peaks(p_deep[band])
    top = sorted(pk, key=lambda i: -p_deep[band][i])[:5]
    top_peaks = [dict(f_hz=round(float(f[band][i]), 3), rel_power=round(float(p_deep[band][i] / p_deep[band][top[0]]), 3))
                 for i in top]
    fc = hr["f_hz"]
    # harmonic check
    h2 = float(np.interp(2 * fc, f, p_deep) / np.median(p_deep[(f >= 0.6) & (f <= 5)]))
    f_raw, p_raw = cardiac.psd(dg, fs, seg_s=16)
    resp_m = (f_raw >= 0.1) & (f_raw <= 0.5)
    resp_f = float(f_raw[resp_m][np.argmax(p_raw[resp_m, deep].mean(1))])
    phase, wmean, wsd = cardiac.fold(hp, fs, 1 / fc)
    # beat-by-beat: sharp upward velocity transients in the deep bands
    vel = np.convolve(np.gradient(hp[:, 3:].mean(1)) * fs, np.ones(5) / 5, mode="same")
    beats = cardiac.detect_beats(vel, fs)
    join_pos = [fidx[k * 240] for k in range(1, len(feats))]
    unreliable = [jp for jp, b in zip(join_pos, bounds) if b["lag_frames"] > cap]
    ibi = np.diff(beats) / fs
    ibi_ok = np.array([not any(b0 < jp <= b1 for jp in unreliable) for b0, b1 in zip(beats[:-1], beats[1:])])

    # ---------- Q2: per-pixel heartbeat-locked motion ----------
    dp = stitch.pixel_displacement(feats, fidx, um_per_rad, tuple(conf["motion"]["smooth_px"]))
    dp = stitch.to_uniform(fidx, dp)
    dp = cardiac.highpass(dp, fs, 0.4).astype(np.float32)
    total_amp = np.abs(cardiac.project(dp, fs, fc))
    dl = cardiac.remove_affine(dp, z_mm, x_mm)
    del dp
    A = {m: np.abs(cardiac.project(dl, fs, m * fc)) for m in (1.0, 2.0)}
    puls = np.sqrt(A[1.0] ** 2 + A[2.0] ** 2)          # heartbeat-locked local motion
    d_hz = 0.15                                        # matched-frequency control: just beside each harmonic
    near = {(h, s_): np.abs(cardiac.project(dl, fs, h * fc + s_ * d_hz)) for h in (1, 2) for s_ in (-1, 1)}
    ctrl = np.sqrt(0.5 * (near[(1, -1)] ** 2 + near[(1, 1)] ** 2) + 0.5 * (near[(2, -1)] ** 2 + near[(2, 1)] ** 2))
    blood = np.mean([fe["pd_blood"] for fe in feats], 0)
    bmode = np.mean([fe["bmode"] for fe in feats], 0)

    m = np.zeros_like(blood, bool); m[8:-8, 8:-8] = True   # drop smoothing borders
    lb, lp, lc, lbm = (np.log(v[m]) for v in (blood, puls, ctrl, bmode))

    def partial(y, x, cov):
        r = lambda u: u - np.polyval(np.polyfit(cov, u, 1), cov)  # noqa: E731
        return float(spearmanr(r(y), r(x))[0])

    stats = dict(
        n_acquisitions=len(feats), acquisitions=[acqs[0], acqs[-1]], duration_s=float(T / fs),
        gap_mode=a.gap_mode, gap_cap_ms=a.cap_ms, fixed_gap_frames=round(fixed, 1),
        heart_rate_by_gap_mode=sensitivity,
        beats=dict(n=int(len(beats)), ibi_median_s=float(np.median(ibi[ibi_ok])) if ibi_ok.any() else None,
                   ibi_iqr_s=[float(v) for v in np.percentile(ibi[ibi_ok], [25, 75])] if ibi_ok.any() else None,
                   n_ibi_reliable=int(ibi_ok.sum())),
        gaps=[dict(after_acq=b["after_acq"], rho=round(float(b["rho"]), 5), est_sep_frames=round(b["lag_frames"], 1),
                   est_missing_ms=round((b["lag_frames"] - 1) / fs * 1e3, 1),
                   used_missing_ms=round(b["missing_frames"] / fs * 1e3, 1)) for b in bounds],
        heart=dict(**{k: round(v, 3) for k, v in hr.items()}, second_harmonic_to_median=round(h2, 2)),
        respiration_peak_hz=round(resp_f, 3),
        top_spectral_peaks_0p3_5hz=top_peaks,
        global_peak_to_peak_um={f"{band_mm[i]:.0f}mm": round(float(np.ptp(wmean[:, i])), 2) for i in range(len(band_mm))},
        map_median_um=dict(pulsatility=float(np.median(puls[m])), control=float(np.median(ctrl[m])),
                           total_at_fc=float(np.median(total_amp[m]))),
        control="amplitude at fc±0.15 Hz and 2fc±0.15 Hz",
        spearman_vs_blood=dict(pulsatility=float(spearmanr(lp, lb)[0]), control=float(spearmanr(lc, lb)[0])),
        spearman_vs_blood_partial_bmode=dict(pulsatility=partial(lp, lb, lbm), control=partial(lc, lb, lbm)),
    )
    (rdir / f"prelim_{tag}_summary.json").write_text(json.dumps(stats, indent=2))
    np.savez_compressed(rdir / f"prelim_{tag}_maps.npz", puls=puls, ctrl=ctrl, total=total_amp, blood=blood, bmode=bmode,
                        x_mm=x_mm, z_mm=z_mm, fc=fc)
    print(json.dumps(stats, indent=2))

    # ---------- Figure 1: heartbeat ----------
    fig = plt.figure(figsize=(13, 8), dpi=150)
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1], hspace=0.45, wspace=0.38)
    ax = fig.add_subplot(gs[0, :])
    show = [1, 3, 5]
    for c, i in zip(SERIES, show):
        ax.plot(t, dg[:, i] - dg[0, i], color=c, lw=1.4, label=f"{band_mm[i]:.0f} mm deep")
    for k in range(1, len(feats)):
        ax.axvline(fidx[k * 240] / fs, color=GRID, lw=0.8, zorder=0)
    yb = (dg[:, 5] - dg[0, 5])[beats]
    ax.plot(t[beats], yb + 6, ls="", marker="v", ms=4, color=INK, label="detected beat")
    for jp in unreliable:
        ax.axvline(jp / fs, color=SERIES[3], lw=1.2, zorder=0)
    ax.set_xlim(0, t[-1]); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_xlabel("time (s), gap-corrected; grey = recording starts, yellow = join whose gap was capped"); ax.set_ylabel("displacement (µm)")
    lo_, hi_ = ax.get_ylim(); ax.set_ylim(lo_, hi_ + 0.25 * (hi_ - lo_))
    ax.legend(frameon=False, ncol=4, loc="upper left", fontsize=8)
    title(ax, f"A · Tissue displacement along the beam, recordings {acqs[0]}–{acqs[-1]} ({T / fs:.1f} s)")

    ax = fig.add_subplot(gs[1, 0])
    for c, i in zip(SERIES, show):
        ax.semilogy(f, p[:, i], color=c, lw=1.4, label=f"{band_mm[i]:.0f} mm")
    for mlt in (1, 2, 3):
        ax.axvline(mlt * fc, color=MUTED, lw=1, ls=(0, (3, 3)))
    ax.text(fc, ax.get_ylim()[1], f" {hr['bpm']:.0f} bpm", color=INK, fontsize=8, va="top")
    sel = (f > 0.3) & (f < 6)
    ax.set_ylim(np.percentile(p[sel][:, show], 2) / 3, p[sel][:, show].max() * 3)
    ax.set_xlim(0, 6); ax.set_xlabel("frequency (Hz)"); ax.set_ylabel("power (µm²/Hz)")
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=8, loc="upper right")
    title(ax, "B · Spectrum; dashes = HR × 1, 2, 3")

    ax = fig.add_subplot(gs[1, 1])
    for c, i in zip(SERIES, show):
        ax.plot(phase, wmean[:, i] - wmean[:, i].mean(), color=c, lw=2)
        ax.fill_between(phase, wmean[:, i] - wmean[:, i].mean() - wsd[:, i] / np.sqrt(T / fs * fc),
                        wmean[:, i] - wmean[:, i].mean() + wsd[:, i] / np.sqrt(T / fs * fc), color=c, alpha=0.15, lw=0)
    ax.set_xlabel("cardiac phase (fraction of one beat)"); ax.set_ylabel("displacement (µm)")
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    title(ax, f"C · Beat-locked average ({1 / fc:.2f} s), ±SEM")

    ax = fig.add_subplot(gs[1, 2])
    ax.hist(ibi[ibi_ok], bins=np.arange(0.4, 2.01, 0.05), color=SERIES[0], edgecolor="white")
    ax.axvline(1 / fc, color=MUTED, lw=1, ls=(0, (3, 3)))
    ax.set_xlabel("interval between detected beats (s)"); ax.set_ylabel("count")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    title(ax, "D · Beat-to-beat intervals")

    ax = fig.add_subplot(gs[1, 3])
    est_ms = [g_["est_missing_ms"] for g_ in stats["gaps"]]
    ax.bar(np.arange(len(est_ms)) + acqs[0] + 0.5, est_ms, width=0.7,
           color=[SERIES[3] if e > a.cap_ms else SERIES[0] for e in est_ms])
    ax.axhline(a.cap_ms, color=MUTED, lw=1, ls=(0, (3, 3)))
    ax.set_xlabel("join after recording"); ax.set_ylabel("estimated dead time (ms)")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    title(ax, "E · Gaps (yellow = capped)")
    fig.savefig(rdir / f"prelim_{tag}_heartbeat.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # ---------- Figure 2: maps ----------
    ext = [x_mm[0], x_mm[-1], z_mm[-1], z_mm[0]]
    fig = plt.figure(figsize=(14, 8.6), dpi=150)
    gs = fig.add_gridspec(2, 3, hspace=0.38, wspace=0.42)

    def img(pos, data, cmap, ttl, label, vmin=None, vmax=None):
        ax = fig.add_subplot(gs[pos])
        im = ax.imshow(data, cmap=cmap, extent=ext, vmin=vmin, vmax=vmax, aspect="equal")
        cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.set_label(label, color=MUTED, fontsize=8)
        cb.outline.set_visible(False)
        ax.set_xlabel("lateral (mm)"); ax.set_ylabel("depth (mm)"); title(ax, ttl)
        return ax

    db = lambda v: 10 * np.log10(v / v.max())  # noqa: E731
    img((0, 0), db(bmode ** 2), "gray", "A · B-mode (mean over recordings)", "dB", -40, 0)
    img((0, 1), db(blood), "magma", "B · Bubble/blood power (what ULM uses)", "dB", -25, 0)
    hi = np.percentile(puls[m], 99)
    img((0, 2), puls, "viridis", f"C · Local heartbeat-locked motion ({fc:.2f} Hz + 2×)", "µm", 0, hi)
    img((1, 0), ctrl, "viridis", "D · Control: just beside each harmonic", "µm", 0, hi)
    img((1, 1), total_amp, "viridis", "E · Total motion at heart rate (incl. bulk)", "µm", 0,
        np.percentile(total_amp[m], 99))

    ax = fig.add_subplot(gs[1, 2])
    q = np.quantile(lb, np.linspace(0, 1, 11))
    cen, mp, mc = [], [], []
    for lo, hi_ in zip(q[:-1], q[1:]):
        s = (lb >= lo) & (lb <= hi_)
        cen.append(np.median(lb[s])); mp.append(np.median(np.exp(lp[s]))); mc.append(np.median(np.exp(lc[s])))
    cen = 10 * np.log10(np.exp(np.array(cen)) / blood.max())
    ax.plot(cen, mp, color=SERIES[0], lw=2, marker="o", ms=6, label="heartbeat-locked")
    ax.plot(cen, mc, color=SERIES[1], lw=2, marker="o", ms=6, label="control (beside harmonics)")
    ax.set_xlabel("bubble/blood power decile (dB)"); ax.set_ylabel("median local motion (µm)")
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=8)
    title(ax, f"F · Motion vs. bubble power (ρ = {stats['spearman_vs_blood']['pulsatility']:.2f} vs "
              f"{stats['spearman_vs_blood']['control']:.2f})")
    fig.savefig(rdir / f"prelim_{tag}_maps.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
