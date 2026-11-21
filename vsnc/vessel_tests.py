"""Spatial tests: do heartbeat-locked motion maps stand out at vessel locations?

Vessels = top 3% of bubble (blood) power. Tests compare in-phase local motion on vessels, in a
1-2 mm ring around them, and directly above vs. below them, against the same statistics with the
vessel mask moved to random places on the same map (keeps any broad pattern fixed).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation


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


TEST_KEYS = ("vessel_minus_rest", "ring_minus_rest", "dipole_above_minus_below")


def run_tests(rels, M, z_mm, x_mm, n_null=300):
    """Vessel tests (raw and with the broad >3 mm pattern removed) plus repeatability of a stack of maps."""
    from .per_recording import combine, random_rotation_null

    comb = combine(rels)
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
    nz = random_rotation_null(rels, lambda m: float(np.median((np.abs(m) / (np.sqrt(np.mean(np.abs(rels - m) ** 2, 0))
                                                                                 / np.sqrt(len(rels)) + 1e-12))[v])), 30)
    out["median_z_rotation_null_95"] = float(np.percentile(nz, 95))
    return comb, out
