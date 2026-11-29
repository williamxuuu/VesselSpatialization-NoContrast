"""Forward model: do the major vessels in the bubble map explain the heartbeat tissue-motion map?

Inverse problems (motion -> vessels) are ill-posed; the forward direction (vessels -> predicted motion)
is well-posed and testable. Each major vessel is treated as a pulsating source whose push spreads into
the tissue through a kernel:

  * "drag" (monopole):  exp(-r/L)                       tissue moving along with the vessel
  * "expansion" (dipole): (dz / (r^2 + r0^2)) exp(-r/L)  axial part of a radial swelling (up above, down below)

A cubic polynomial in depth/lateral is always fitted alongside, so a generic smooth pattern (e.g. the
centre of the slice moving more) cannot be credited to the vessels. Kernels are chosen on one half of
the recordings and scored on the other half. The score is compared with the same procedure run on
vessel maps moved to wrong places (whole map shifted, or each vessel scrambled within the central region).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation, center_of_mass, gaussian_filter, label
from scipy.signal import fftconvolve
from scipy.stats import rankdata

KERNEL_L_MM = (0.5, 1.0, 2.0, 4.0, 8.0)


def _ngf(a, sigma, w):
    """Gaussian smoothing normalised to the imaged region (no edge artefacts)."""
    return gaussian_filter(a * w, sigma) / np.maximum(gaussian_filter(w.astype(float), sigma), 1e-6)


def major_vessels(blood, z_mm, x_mm, excess_db=2.0, min_area_mm2=1.0, border=8, max_depth_mm=38.5):
    """Major vessels = blobs whose bubble power stands >= excess_db above the 3 mm local background."""
    dz, dx = z_mm[1] - z_mm[0], x_mm[1] - x_mm[0]
    bdb = np.maximum(10 * np.log10(np.maximum(blood, 1e-30) / blood.max()), -40)
    img = (z_mm[:, None] < 39.5) & (bdb > -25)
    ex = (_ngf(bdb, (0.5 / dz, 0.5 / dx), img) - _ngf(bdb, (3 / dz, 3 / dx), img)) * img
    valid = np.zeros_like(ex, bool); valid[border:-border, border:-border] = True
    valid &= z_mm[:, None] < max_depth_mm
    lab, _ = label((ex > excess_db) & valid)
    areas = np.bincount(lab.ravel()) * dz * dx; areas[0] = 0
    ids = np.nonzero(areas >= min_area_mm2)[0]
    comps = [lab == i for i in ids]
    major = np.isin(lab, ids)
    S = np.where(major, np.maximum(ex, 0), 0.0)
    info = []
    for c in comps:
        ci, cj = center_of_mass(c)
        info.append(dict(z_mm=float(np.interp(ci, np.arange(len(z_mm)), z_mm)), x_mm=float(np.interp(cj, np.arange(len(x_mm)), x_mm)),
                         area_mm2=float(c.sum() * dz * dx), peak_excess_db=float(S[c].max())))
    return dict(excess=ex, valid=valid, major=major, S=S, comps=comps, info=info, dz=dz, dx=dx)


def kernels(dz, dx, Ls=KERNEL_L_MM, half_mm=15.0, r0_mm=0.5):
    kz = np.arange(-int(half_mm / dz), int(half_mm / dz) + 1) * dz
    kx = np.arange(-int(half_mm / dx), int(half_mm / dx) + 1) * dx
    RZ, RX = np.meshgrid(kz, kx, indexing="ij"); R = np.hypot(RZ, RX)
    K = {}
    for L in Ls:
        K[("mono", L)] = np.exp(-R / L)
        K[("dip", L)] = RZ / (R ** 2 + r0_mm ** 2) * np.exp(-R / L)
    return K


def poly_basis(z_mm, x_mm, order=3):
    Zn = (z_mm[:, None] - z_mm.mean()) / 10 + 0 * x_mm[None]
    Xn = 0 * z_mm[:, None] + (x_mm[None] - x_mm.mean()) / 10
    return np.stack([Zn ** i * Xn ** j for i in range(order + 1) for j in range(order + 1) if i + j <= order], -1)


def design(S, K, mask):
    return {k: fftconvolve(S, v, mode="same")[mask] for k, v in K.items()}


def _r2(A, y, c):
    res = y - A @ c; d = y - y.mean(); return 1 - res @ res / (d @ d)


def heldout_gain(D, P, ytr, yte, Ls):
    """Pick (drag L, expansion L) on the training map; return held-out R^2 gain over the polynomial alone."""
    c0 = np.linalg.lstsq(P, ytr, rcond=None)[0]; base = _r2(P, yte, c0)
    best = None
    for Lm in Ls:
        for Ld in Ls:
            A = np.column_stack([P, D[("mono", Lm)], D[("dip", Ld)]])
            c = np.linalg.lstsq(A, ytr, rcond=None)[0]; s = _r2(A, ytr, c)
            if best is None or s > best[0]:
                best = (s, Lm, Ld, c, A)
    _, Lm, Ld, c, A = best
    return float(_r2(A, yte, c) - base), dict(L_drag=Lm, L_expansion=Ld, coef_drag=float(c[-2]), coef_expansion=float(c[-1]))


class Nulls:
    """Vessel maps moved to wrong places."""

    def __init__(self, V, z_mm, x_mm, seed=7):
        self.V, self.rng = V, np.random.default_rng(seed)
        self.zc = np.nonzero(np.abs(z_mm - 27) < 9)[0]; self.xc = np.nonzero(np.abs(x_mm) < 12)[0]
        self.cents = [center_of_mass(c) for c in V["comps"]]

    def shift(self, A=None, min_mm=3.0, max_mm=12.0):
        V = self.V; A = V["S"] if A is None else A
        while True:
            sz, sx = self.rng.uniform(-max_mm, max_mm, 2)
            if np.hypot(sz, sx) < min_mm:
                continue
            out = np.roll(A, (int(round(sz / V["dz"])), int(round(sx / V["dx"]))), (0, 1)) * V["valid"]
            if out.sum() > 0.8 * (A * V["valid"]).sum():
                return out

    def scramble(self):
        V = self.V; S = np.zeros_like(V["S"])
        for c, (ci, cj) in zip(V["comps"], self.cents):
            Sc0 = np.where(c, V["S"], 0)
            while True:
                ti, tj = self.rng.choice(self.zc), self.rng.choice(self.xc)
                if np.hypot((ti - ci) * V["dz"], (tj - cj) * V["dx"]) < 3:
                    continue
                Sc = np.roll(Sc0, (int(ti - ci), int(tj - cj)), (0, 1)) * V["valid"]
                if Sc.sum() > 0.9 * Sc0.sum():
                    S += Sc; break
        return S


def matched_filter_map(y_map, K, P, mask, step=(5, 4)):
    """Motion-only source scan: at each candidate point, how well does one source there explain the
    (polynomial-removed) motion map? Returns candidate indices and normalised scores."""
    Q, _ = np.linalg.qr(P[mask])
    resid = lambda a: a - Q @ (Q.T @ a)
    y = resid(y_map[mask])
    cand = [(i, j) for i in range(0, mask.shape[0], step[0]) for j in range(0, mask.shape[1], step[1]) if mask[i, j]]
    sc = np.empty(len(cand))
    for n, (i, j) in enumerate(cand):
        d = np.zeros(mask.shape); d[i, j] = 1
        col = resid(fftconvolve(d, K, mode="same")[mask])
        sc[n] = col @ y / np.linalg.norm(col)
    return np.array(cand), sc


def auc(score, pos, neg):
    r = rankdata(np.r_[score[pos], score[neg]]); n1 = pos.sum()
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * neg.sum()))


def dilate(M, r_mm, dz, dx):
    return binary_dilation(M, np.ones((int(2 * r_mm / dz) + 1, int(2 * r_mm / dx) + 1)))


def flow_vessels(mean_v_half1, mean_v_half2, V, z_mm, x_mm, min_speed_mm_s=2.0, min_area_mm2=1.0):
    """Vessel map from blood flow plus bubble brightness.

    A pixel belongs to a flowing vessel when its mean axial blood velocity is at least ``min_speed_mm_s`` with the same
    sign in both halves of the session. The result is the union of those flowing vessels and the bright-blob vessels
    from ``major_vessels`` (which also catches vessels whose flow runs across the beam). Components smaller than
    ``min_area_mm2`` are dropped; vessels are numbered by depth, then lateral position.
    """
    dz, dx, valid = V["dz"], V["dx"], V["valid"]
    flow = (np.sign(mean_v_half1) == np.sign(mean_v_half2)) & (np.minimum(np.abs(mean_v_half1), np.abs(mean_v_half2)) >= min_speed_mm_s) & valid
    lab, _ = label(flow | V["major"])
    areas = np.bincount(lab.ravel()) * dz * dx; areas[0] = 0
    comps = [lab == i for i in np.nonzero(areas >= min_area_mm2)[0]]
    cents = [center_of_mass(c) for c in comps]
    order = sorted(range(len(comps)), key=lambda k: (round(cents[k][0] * dz / 2), cents[k][1]))
    comps = [comps[k] for k in order]; cents = [cents[k] for k in order]
    info = []
    for c, (ci, cj) in zip(comps, cents):
        by_flow, by_bright = bool((c & flow).any()), bool((c & V["major"]).any())
        info.append(dict(z_mm=float(np.interp(ci, np.arange(len(z_mm)), z_mm)), x_mm=float(np.interp(cj, np.arange(len(x_mm)), x_mm)), area_mm2=float(c.sum() * dz * dx),
                         detected_by="flow + brightness" if by_flow and by_bright else ("flow" if by_flow else "brightness")))
    return dict(comps=comps, info=info, mask=np.any(comps, axis=0) if comps else np.zeros_like(valid), flow_mask=flow)
