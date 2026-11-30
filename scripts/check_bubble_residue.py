"""Is the stronger-clutter-filter signal (SVD band 96-180) left-over microbubble echo? (uses existing work/3d outputs)

Bubble concentration drifts over the session; red-blood-cell Doppler does not. So, across recordings and within each
vessel, compare the band power with the bubble-dominated blood power (SVD 25-240, ``pd_mean``):

  * slope of log band power on log bubble power ~ 1  -> the band rises and falls with the bubbles (bubble residue)
  * slope ~ 0 while bubble power varies               -> the band does not follow the bubbles (red cells, noise or tissue)

Recording-wide changes (coupling, gain) move every band together, so the main regression includes the recording's
tissue energy (SVD 1-24), which carries essentially no bubble echo. The highest SVD components (181-240) are NOT used as
a noise covariate in the main result: they also contain bubble echo (they track bubble power), so adjusting for them
removes the effect being tested. That version is reported only as a labelled sensitivity check. The same test is run
on tissue far from vessels as a reference. Writes results/3d/bubble_residue.json and results/3d/bubble_residue.png.

    python -I scripts/check_bubble_residue.py --vols work/3d --out results/3d
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from scipy.ndimage import binary_dilation, label

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vsnc.plotting import GRID, INK, MUTED, SERIES, title  # noqa: E402


def regress(yv, xv, covs):
    """OLS of y on [1, x, covariates]; returns slope on x, its standard error and the partial correlation."""
    A = np.column_stack([np.ones_like(xv), xv] + covs)
    c, *_ = np.linalg.lstsq(A, yv, rcond=None)
    res = yv - A @ c; dof = max(len(yv) - A.shape[1], 1)
    cov = np.linalg.pinv(A.T @ A) * (res @ res / dof)
    B = np.column_stack([np.ones_like(xv)] + covs)                       # partial correlation: residualise both on covariates
    rx = xv - B @ np.linalg.lstsq(B, xv, rcond=None)[0]; ry = yv - B @ np.linalg.lstsq(B, yv, rcond=None)[0]
    return float(c[1]), float(np.sqrt(cov[1, 1])), float(np.corrcoef(rx, ry)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vols", default="work/3d"); ap.add_argument("--out", default="results/3d")
    ap.add_argument("--qc", default="results/motion_maps/summary.json")
    a = ap.parse_args()
    Vd, R = Path(a.vols), Path(a.out); R.mkdir(parents=True, exist_ok=True)
    g = np.load(Vd / "grid.npz"); y, z, x = g["y_m"], g["z_m"], g["x_m"]
    dy = float(y[1] - y[0]) if len(y) > 1 else 1e-3; dz, dx = float(z[1] - z[0]), float(x[1] - x[0])
    excluded = set(json.loads(Path(a.qc).read_text()).get("excluded_high_motion", [])) if Path(a.qc).exists() else set()
    files = [f for f in sorted(Vd.glob("vol_[0-9][0-9][0-9].npz")) if int(f.stem[4:]) not in excluded]
    shape = (len(y), len(z), len(x))
    valid = np.zeros(shape, bool); valid[:, 8:-8, 8:-8] = True; valid &= (z[None, :, None] < 0.0385)

    # vessels from mean flow (same rule as analyze_3d: consistent >= 2 mm/s in both halves, components >= 2 mm^3)
    acqs = [int(f.stem[4:]) for f in files]
    vm = {h: np.mean([np.load(f)["vel_mean"].astype(np.float32) for f, i in zip(files, acqs) if (i < 108) == (h == "first")], 0)
          for h in ("first", "second")}
    flow = (np.sign(vm["first"]) == np.sign(vm["second"])) & (np.minimum(np.abs(vm["first"]), np.abs(vm["second"])) >= 2.0) & valid
    lab, nlab = label(flow); vol = np.bincount(lab.ravel()) * dy * dz * dx * 1e9; vol[0] = 0
    ids = [i for i in np.nonzero(vol >= 2.0)[0]]
    vessels = np.isin(lab, ids)
    far = valid & ~binary_dilation(vessels, np.ones((max(1, int(4e-3 / dy) + 1), int(4e-3 / dz) + 1, int(4e-3 / dx) + 1)))

    # per recording: mean log10 power per region, and recording-wide noise / tissue energies
    regions = {"vessels (all)": vessels, "far from vessels": far} | {f"vessel {k + 1}": lab == i for k, i in enumerate(ids)}
    ser = {r: {"bubble": [], "band": []} for r in regions}; noise, tissue = [], []
    for f in files:
        d = np.load(f); pd, bd = d["pd_mean"].astype(np.float32), d["band_mean"].astype(np.float32)   # log10 power
        for r, M in regions.items():
            ser[r]["bubble"].append(float(np.nanmean(pd[M]))); ser[r]["band"].append(float(np.nanmean(bd[M])))
        s = d["svals"].astype(np.float64) ** 2
        noise.append(np.log10(s[180:].sum())); tissue.append(np.log10(s[:24].sum()))
    noise, tissue = np.array(noise), np.array(tissue)

    out = dict(n_recordings=len(files), n_vessels=len(ids), regions={})
    for r in regions:
        b, s = 10 * np.array(ser[r]["bubble"]), 10 * np.array(ser[r]["band"])       # dB
        slope, se, pr = regress(s, b, [10 * tissue])
        slope0, se0, _ = regress(s, b, [])
        slope_n, se_n, _ = regress(s, b, [10 * noise, 10 * tissue])        # biased: SVD 181-240 contains bubble echo
        out["regions"][r] = dict(voxels=int(regions[r].sum()), bubble_power_range_db=float(np.percentile(b, 95) - np.percentile(b, 5)),
                                 slope_band_on_bubble=slope, slope_se=se, partial_r=pr, slope_no_covariates=slope0, slope_no_covariates_se=se0,
                                 sensitivity_with_svd181_240_covariate_biased=slope_n,
                                 r_bubble_vs_svd181_240=float(np.corrcoef(b, 10 * noise)[0, 1]))
    v, fr = out["regions"]["vessels (all)"], out["regions"]["far from vessels"]
    sl, se_ = v["slope_band_on_bubble"], v["slope_se"]
    out["reading"] = ("band follows bubble concentration (mostly bubble residue)" if sl - 2 * se_ > 0.7
                      else "band partly follows bubble concentration (partly bubble residue)" if sl - 2 * se_ > 0.1
                      else "band does not follow bubble concentration" if sl + 2 * se_ < 0.3 else "inconclusive")
    (R / "bubble_residue.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out["regions"][k] for k in ("vessels (all)", "far from vessels")}, indent=1)); print("reading:", out["reading"])

    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2), dpi=150)
    for ax, r, col in ((axs[0], "vessels (all)", SERIES[0]), (axs[1], "far from vessels", MUTED)):
        b, s = 10 * np.array(ser[r]["bubble"]), 10 * np.array(ser[r]["band"])
        ax.scatter(b - b.mean(), s - s.mean(), s=10, color=col)
        lim = np.array([b.min() - b.mean(), b.max() - b.mean()]); ax.plot(lim, lim, color=INK, lw=0.8, ls="--", label="slope 1 (pure bubble residue)")
        o = out["regions"][r]; ax.set_xlabel("bubble power, relative (dB)"); ax.set_ylabel("stronger-filter power, relative (dB)")
        ax.legend(frameon=False, fontsize=7); ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
        title(ax, f"{'A' if r.startswith('vessels') else 'B'} · {r}: slope {o['slope_band_on_bubble']:.2f} ± {o['slope_se']:.2f}\n(one dot per recording; tissue level regressed out)")
    ax = axs[2]; keys = [k for k in out["regions"] if k.startswith("vessel ")]
    sl = [out["regions"][k]["slope_band_on_bubble"] for k in keys]; se = [out["regions"][k]["slope_se"] for k in keys]
    ax.errorbar(range(1, len(keys) + 1), sl, yerr=np.array(se) * 2, fmt="o", color=SERIES[0], ms=4, lw=1)
    ax.axhline(1, color=INK, lw=0.8, ls="--"); ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xlabel("vessel #"); ax.set_ylabel("slope (± 2 SE)"); ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    title(ax, "C · Per vessel: does the band follow the bubbles?\n(1 = residue, 0 = independent)")
    fig.tight_layout(); fig.savefig(R / "bubble_residue.png", bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
