"""Artery/vein labels from flow direction and branching topology of ULM bubble tracks.

Per-segment heartbeat pulsatility sits at its noise floor (about 23 passes per 0.5 mm segment, where 300-9000 are
needed), but flow DIRECTION is reproducible from a handful of passes. Arteries split (one branch flows into a junction,
two or more flow out); veins merge (two or more in, one out). This script:

  1. voxelises all track points (0.2 mm), smooths density and the mean unit-velocity field;
  2. finds vessel centrelines as voxels whose density peaks across the local flow direction (no skeletonisation
     library needed), links them into a minimum spanning forest and prunes short spurs;
  3. splits the forest into branches, orients each branch from the track passes that run along it (sign test);
  4. classifies junctions (diverging = arterial, converging = venous, all-in/all-out = physically impossible) and
     labels branches by the junctions they touch;
  5. checks itself: impossible-junction rate and tree purity against random branch flips, split-half agreement of
     junction types, and heartbeat pulsatility pooled over artery- vs vein-labelled tracks (thousands of passes).

    python -I scripts/av_topology.py --tracks /path/tracks_all.pkl --out results/av_topology
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import networkx as nx
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scipy.stats import binomtest

FS = 222.4306816130359


def harmonic(speed, phase):
    n = len(speed); m = speed.mean(); s = speed - m
    z = np.sum(s * np.exp(-2j * np.pi * phase)); den = np.sum(s ** 2)
    R = abs(z) ** 2 / den if den > 0 else 0.0
    return m, 2 * (2 / n) * abs(z) / m, float(np.exp(-R))      # mean, PI, p


def load_points(path, phase_npz, qc):
    d = pickle.load(open(path, "rb")); T = d["tracks_smoothed"] or d["tracks"]; fp = int(d["frames_per_acq"])
    P = np.load(phase_npz); row = {int(v): i for i, v in enumerate(P["acq"])}
    exc = set(json.loads(Path(qc).read_text()).get("excluded_high_motion", [])) if Path(qc).exists() else set()
    out = {k: [] for k in ("pos", "vel", "tid", "acq", "ph", "phc")}
    for ti, t in enumerate(T):
        pos = np.asarray(t["positions"], float); fr = np.asarray(t["frames"], float); a = int(t["acq_index"])
        if len(pos) < 5 or a in exc or a not in row:
            continue
        fia = np.clip(np.round(fr).astype(int) - a * fp, 0, fp - 1)
        out["pos"].append(pos); out["vel"].append(np.gradient(pos, fr, axis=0) * FS)
        out["tid"].append(np.full(len(pos), ti)); out["acq"].append(np.full(len(pos), a))
        out["ph"].append(P["phase"][row[a]][fia]); out["phc"].append(P["phase_ctrl"][row[a]][fia])
    return {k: np.concatenate(v) for k, v in out.items()}


def fields(pos, unit, lo, shape, h, sigma):
    idx = np.clip(np.floor((pos - lo) / h).astype(int), 0, np.array(shape) - 1)
    cnt = np.zeros(shape); np.add.at(cnt, tuple(idx.T), 1)
    F = np.zeros((3,) + tuple(shape))
    for c in range(3):
        np.add.at(F[c], tuple(idx.T), unit[:, c])
    D = ndi.gaussian_filter(cnt, sigma); F = np.stack([ndi.gaussian_filter(F[c], sigma) for c in range(3)])
    return cnt, D, F


def centreline(D, F, thr, coh_min, h):
    """Voxels above threshold, coherent in direction, and a density ridge across the flow direction."""
    nF = np.linalg.norm(F, axis=0); coh = nF / np.maximum(D, 1e-9)
    cand = np.argwhere((D >= thr) & (coh >= coh_min))
    u = (F[:, cand[:, 0], cand[:, 1], cand[:, 2]] / nF[cand[:, 0], cand[:, 1], cand[:, 2]]).T
    a = np.where(np.abs(u[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    e1 = np.cross(u, a); e1 /= np.linalg.norm(e1, axis=1, keepdims=True); e2 = np.cross(u, e1)
    d0 = D[tuple(cand.T)]; keep = np.ones(len(cand), bool)
    for e in (e1, e2):
        for s in (1.0, -1.0):
            q = (cand + s * 1.0 * e).T                       # one voxel (h) across the vessel
            keep &= d0 >= ndi.map_coordinates(D, q, order=1, mode="nearest") - 1e-9
    return cand[keep], u[keep]


def skeleton(D, F, thr, coh_min, min_vox):
    """3D skeleton of the vessel mask (density above threshold and coherent flow direction)."""
    from skimage.morphology import skeletonize
    coh = np.linalg.norm(F, axis=0) / np.maximum(D, 1e-9)
    mask = ndi.binary_closing((D >= thr) & (coh >= coh_min), structure=np.ones((3, 3, 3)), iterations=1)
    lab, n = ndi.label(mask, structure=np.ones((3, 3, 3)))
    sizes = np.bincount(lab.ravel()); keep = sizes >= min_vox; keep[0] = False
    mask = keep[lab]
    return np.argwhere(skeletonize(mask)), int(mask.sum())


def build_forest(xyz, r_link, min_comp):
    tree = cKDTree(xyz); pairs = tree.query_pairs(r_link, output_type="ndarray")
    G = nx.Graph(); G.add_nodes_from(range(len(xyz)))
    w = np.linalg.norm(xyz[pairs[:, 0]] - xyz[pairs[:, 1]], axis=1)
    G.add_weighted_edges_from(zip(pairs[:, 0].tolist(), pairs[:, 1].tolist(), w.tolist()))
    M = nx.minimum_spanning_tree(G)
    small = [n for c in nx.connected_components(M) if len(c) < min_comp for n in c]
    M.remove_nodes_from(small)
    return M


def branches(M):
    """Paths between key nodes (degree != 2). Returns list of node lists."""
    key = {n for n in M if M.degree(n) != 2}; seen = set(); out = []
    for k in key:
        for nb in M.neighbors(k):
            if (k, nb) in seen:
                continue
            path = [k, nb]; seen.add((k, nb)); seen.add((nb, k))
            while path[-1] not in key:
                nxt = [x for x in M.neighbors(path[-1]) if x != path[-2]][0]
                seen.add((path[-1], nxt)); seen.add((nxt, path[-1])); path.append(nxt)
            seen.add((path[-1], path[-2])); out.append(path)
    # isolated cycles cannot occur in a tree; components that are a single path have two key ends (degree 1)
    return out


def path_len(xyz, p):
    return float(np.linalg.norm(np.diff(xyz[p], axis=0), axis=1).sum())


def prune(M, xyz, min_len, rounds=4):
    for _ in range(rounds):
        rm = []
        for p in branches(M):
            ends = (M.degree(p[0]), M.degree(p[-1]))
            if 1 in ends and max(ends) >= 3 and path_len(xyz, p) < min_len:
                leaf_first = M.degree(p[0]) == 1
                rm += p[:-1] if leaf_first else p[1:]
        if not rm:
            break
        M.remove_nodes_from(set(rm))
    return M


def orient(paths, xyz, pts_pos, pts_unit, pts_tid, pts_half, r_assign, min_passes, alpha):
    """For each branch: sign of flow along the path direction from per-pass mean projections (sign test)."""
    nodes = np.concatenate(paths); owner = np.concatenate([np.full(len(p), i) for i, p in enumerate(paths)])
    tang = np.concatenate([np.gradient(xyz[p], axis=0) for p in paths]); tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
    dist, j = cKDTree(xyz[nodes]).query(pts_pos, distance_upper_bound=r_assign)
    ok = np.isfinite(dist); j = j[ok]
    proj = np.einsum("ij,ij->i", pts_unit[ok], tang[j]); br = owner[j]; tid = pts_tid[ok]; half = pts_half[ok]
    key = br.astype(np.int64) * (int(tid.max()) + 1) + tid
    uk, inv = np.unique(key, return_inverse=True); inv = inv.ravel()
    pproj = np.bincount(inv, proj) / np.bincount(inv); pbr = uk // (int(tid.max()) + 1)
    phalf = np.round(np.bincount(inv, half) / np.bincount(inv)).astype(int)
    res = []
    for b in range(len(paths)):
        res_b = {}
        for nm, sel in (("all", pbr == b), ("h1", (pbr == b) & (phalf == 0)), ("h2", (pbr == b) & (phalf == 1))):
            v = pproj[sel]; n = len(v); npos = int((v > 0).sum())
            mp = min_passes if nm == "all" else max(4, min_passes // 2)
            if n < mp:
                res_b[nm] = (0, n, 1.0); continue
            p = binomtest(npos, n, 0.5).pvalue
            res_b[nm] = (int(np.sign(npos - n / 2)) if p < alpha else 0, n, float(p))
        res.append(res_b)
    pt_branch = np.full(len(pts_pos), -1); pt_branch[np.where(ok)[0]] = br
    return res, pt_branch


def cluster_junctions(M, paths, blen, merge_mm):
    """Junction nodes joined by a branch shorter than merge_mm are one junction (a crossing or a split junction
    in the spanning tree). Returns {node: cluster id} for every node of degree >= 3."""
    J = [n for n in M if M.degree(n) >= 3]; parent = {n: n for n in J}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for b, p in enumerate(paths):
        if M.degree(p[0]) >= 3 and M.degree(p[-1]) >= 3 and blen[b] < merge_mm:
            parent[find(p[0])] = find(p[-1])
    return {n: find(n) for n in J}


def junctions(M, paths, signs, clus):
    """signs[b]: +1 flow along path order, -1 against, 0 unknown. Returns {cluster: [n_in, n_out, n_unknown]};
    branches internal to a cluster are ignored."""
    inc = {}
    for b, p in enumerate(paths):
        s = signs[b]; c0, c1 = clus.get(p[0]), clus.get(p[-1])
        if c0 is not None and c0 == c1:
            continue
        for c, toward in ((c0, -1), (c1, +1)):            # +1 along path flows toward p[-1]
            if c is None:
                continue
            st = inc.setdefault(c, [0, 0, 0])
            if s == 0:
                st[2] += 1
            elif s == toward:
                st[0] += 1
            else:
                st[1] += 1
    return inc


def jtype(n_in, n_out, n_unk):
    if n_unk:
        return "unresolved"
    if n_in == 0 or n_out == 0:
        return "impossible"
    if n_in == 1 and n_out >= 2:
        return "diverging"
    if n_out == 1 and n_in >= 2:
        return "converging"
    return "mixed"


def junction_stats(M, paths, signs, clus):
    J = junctions(M, paths, signs, clus); t = {n: jtype(*v) for n, v in J.items()}
    c = {k: sum(1 for v in t.values() if v == k) for k in ("diverging", "converging", "impossible", "mixed", "unresolved")}
    return t, c


def label_branches(M, paths, jt, clus):
    """Branch label: votes from its end junctions (diverging=+1 artery, converging=-1 vein); then component majority
    fills branches with no resolved junction, only if the component is pure."""
    lab = np.zeros(len(paths)); comp_of = {}
    for ci, comp in enumerate(nx.connected_components(M)):
        for n in comp:
            comp_of[n] = ci
    vote = {"diverging": 1, "converging": -1}
    comp_votes = {}
    for b, p in enumerate(paths):
        v = sum(vote.get(jt.get(clus.get(e)), 0) for e in (p[0], p[-1]) if clus.get(e) is not None)
        lab[b] = np.sign(v)
    for n, t in jt.items():
        if t in vote:
            comp_votes.setdefault(comp_of[n], []).append(vote[t])
    comp_label = {c: (int(np.sign(sum(v))) if (abs(sum(v)) == len(v)) else 0) for c, v in comp_votes.items()}
    for b, p in enumerate(paths):
        if lab[b] == 0:
            lab[b] = comp_label.get(comp_of[p[0]], 0)
    return lab.astype(int), comp_votes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--phase", default="assets/beat_phase.npz"); ap.add_argument("--qc", default="results/motion_maps/summary.json")
    ap.add_argument("--centreline", choices=["ridge", "skeleton"], default="ridge",
                    help="ridge (default) won the comparison; skeleton = skimage 3D skeleton of the mask")
    ap.add_argument("--min-mask-vox", type=int, default=50, help="drop mask components smaller than this (voxels)")
    ap.add_argument("--voxel-mm", type=float, default=0.2); ap.add_argument("--sigma-vox", type=float, default=1.0)
    ap.add_argument("--thr", type=float, default=2.0, help="smoothed points per voxel for the vessel mask")
    ap.add_argument("--coh-min", type=float, default=0.5); ap.add_argument("--link-mm", type=float, default=0.45)
    ap.add_argument("--min-comp", type=int, default=15); ap.add_argument("--spur-mm", type=float, default=1.0); ap.add_argument("--merge-mm", type=float, default=1.5)
    ap.add_argument("--assign-mm", type=float, default=0.5); ap.add_argument("--min-passes", type=int, default=10)
    ap.add_argument("--alpha", type=float, default=0.01); ap.add_argument("--n-null", type=int, default=2000)
    a = ap.parse_args(); O = Path(a.out); O.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    pts = load_points(a.tracks, a.phase, a.qc)
    unit = pts["vel"] / np.maximum(np.linalg.norm(pts["vel"], axis=1, keepdims=True), 1e-9)
    half = (pts["acq"] >= 108).astype(int)
    h = a.voxel_mm; lo = pts["pos"].min(0) - 2 * h; shape = tuple(np.ceil((pts["pos"].max(0) + 2 * h - lo) / h).astype(int))
    cnt, D, F = fields(pts["pos"], unit, lo, shape, h, a.sigma_vox)
    if a.centreline == "skeleton":
        cl, mask_vox = skeleton(D, F, a.thr, a.coh_min, a.min_mask_vox); link = np.sqrt(3) * h * 1.01   # 26-neighbours
    else:
        cl, _ = centreline(D, F, a.thr, a.coh_min, h); mask_vox = None; link = a.link_mm
    xyz = lo + (cl + 0.5) * h
    print(f"points {len(pts['pos'])}; grid {shape}; {a.centreline} voxels {len(cl)} (mask {mask_vox})", flush=True)

    M = build_forest(xyz, link, a.min_comp); M = prune(M, xyz, a.spur_mm)
    paths = [p for p in branches(M) if len(p) >= 2]
    print(f"forest: {M.number_of_nodes()} nodes, {nx.number_connected_components(M)} trees, {len(paths)} branches, "
          f"{sum(1 for n in M if M.degree(n) >= 3)} junction nodes", flush=True)

    ori, pt_branch = orient(paths, xyz, pts["pos"], unit, pts["tid"], half, a.assign_mm, a.min_passes, a.alpha)
    s_all = np.array([o["all"][0] for o in ori]); s1 = np.array([o["h1"][0] for o in ori]); s2 = np.array([o["h2"][0] for o in ori])
    both = (s1 != 0) & (s2 != 0)
    print(f"branches oriented: {(s_all != 0).sum()}/{len(paths)}; split-half sign agreement {(s1[both] == s2[both]).mean():.3f} "
          f"(n={both.sum()})", flush=True)

    blen = np.array([path_len(xyz, p) for p in paths]); clus = cluster_junctions(M, paths, blen, a.merge_mm)
    jt, jc = junction_stats(M, paths, s_all, clus)
    resolved = jc["diverging"] + jc["converging"] + jc["impossible"] + jc["mixed"]
    print("junctions:", jc, flush=True)

    # null: flip the sign of every oriented branch at random
    null_imp, null_pure = [], []
    comp_of = {n: ci for ci, c in enumerate(nx.connected_components(M)) for n in c}
    def purity(jt_):
        cv = {}
        for n, t in jt_.items():
            if t in ("diverging", "converging"):
                cv.setdefault(comp_of[n], []).append(1 if t == "diverging" else -1)
        multi = [v for v in cv.values() if len(v) >= 2]
        return (np.mean([abs(sum(v)) == len(v) for v in multi]) if multi else np.nan), len(multi)
    pur, n_multi = purity(jt)
    for _ in range(a.n_null):
        sn = s_all * rng.choice([-1, 1], len(s_all)); jtn, jcn = junction_stats(M, paths, sn, clus)
        r = jcn["diverging"] + jcn["converging"] + jcn["impossible"] + jcn["mixed"]
        null_imp.append(jcn["impossible"] / r if r else np.nan); null_pure.append(purity(jtn)[0])
    null_imp = np.array(null_imp); null_pure = np.array(null_pure)
    imp = jc["impossible"] / resolved if resolved else np.nan
    p_imp = float((np.sum(null_imp <= imp) + 1) / (len(null_imp) + 1))
    p_pur = float((np.sum(null_pure >= pur) + 1) / (len(null_pure) + 1)) if np.isfinite(pur) else np.nan
    print(f"impossible junctions {imp:.3f} vs null {np.nanmean(null_imp):.3f} (p={p_imp:.4f}); "
          f"tree purity {pur:.3f} over {n_multi} trees with >=2 typed junctions vs null {np.nanmean(null_pure):.3f} (p={p_pur:.4f})", flush=True)

    # split-half junction types
    jt1, _ = junction_stats(M, paths, s1, clus); jt2, _ = junction_stats(M, paths, s2, clus)
    typed = [n for n in jt1 if jt1[n] in ("diverging", "converging") and jt2.get(n) in ("diverging", "converging")]
    sh_agree = float(np.mean([jt1[n] == jt2[n] for n in typed])) if typed else np.nan
    print(f"split-half junction type agreement {sh_agree:.3f} (n={len(typed)})", flush=True)

    lab, comp_votes = label_branches(M, paths, jt, clus)
    print(f"branch labels: artery {int((lab > 0).sum())} ({blen[lab > 0].sum():.0f} mm), vein {int((lab < 0).sum())} "
          f"({blen[lab < 0].sum():.0f} mm), unlabelled {int((lab == 0).sum())} ({blen[lab == 0].sum():.0f} mm)", flush=True)

    # independent check: heartbeat pulsatility pooled over artery- vs vein-labelled track passes
    pt_lab = np.where(pt_branch >= 0, lab[np.maximum(pt_branch, 0)], 0)
    speed = np.linalg.norm(pts["vel"], axis=1); puls = {}
    for nm, L in (("artery", 1), ("vein", -1), ("unlabelled", 0)):
        fin = np.isfinite(pts["ph"]) & np.isfinite(pts["phc"])
        sel = ((pt_lab == L) & (pt_branch >= 0) if L != 0 else (pt_lab == 0)) & fin
        tid = pts["tid"][sel]
        if len(tid) == 0:
            continue
        uk, inv = np.unique(tid, return_inverse=True); inv = inv.ravel(); c = np.bincount(inv)
        sp = np.bincount(inv, speed[sel]) / c
        def cm(ph):
            z = np.bincount(inv, np.cos(2 * np.pi * ph[sel]), len(uk)) + 1j * np.bincount(inv, np.sin(2 * np.pi * ph[sel]), len(uk))
            return (np.angle(z) / (2 * np.pi)) % 1
        mb, pib, pb = harmonic(sp, cm(pts["ph"])); _, pic, pc = harmonic(sp, cm(pts["phc"]))
        # bootstrap CI of PI_beat over passes
        bs = []
        phb = cm(pts["ph"])
        for _ in range(500):
            k = rng.integers(0, len(sp), len(sp)); bs.append(harmonic(sp[k], phb[k])[1])
        puls[nm] = dict(n_passes=int(len(uk)), mean_speed_mm_s=float(mb), PI_beat=float(pib), p_beat=pb,
                        PI_beat_ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], PI_ctrl=float(pic), p_ctrl=pc)
        print(f"  {nm}: {len(uk)} passes, speed {mb:.1f} mm/s, PI beat {pib:.3f} [{np.percentile(bs, 2.5):.3f}, "
              f"{np.percentile(bs, 97.5):.3f}] p={pb:.1e}; ctrl {pic:.3f}", flush=True)

    # branch-level permutation test: is pooled PI higher on artery- than on vein-labelled branches?
    fin = np.isfinite(pts["ph"]); selb = (pt_branch >= 0) & fin; tmax = int(pts["tid"].max()) + 1
    kb = pt_branch[selb].astype(np.int64) * tmax + pts["tid"][selb]
    ukb, invb = np.unique(kb, return_inverse=True); invb = invb.ravel(); nb_ = np.bincount(invb)
    spb = np.bincount(invb, speed[selb]) / nb_
    zb = np.bincount(invb, np.cos(2 * np.pi * pts["ph"][selb])) + 1j * np.bincount(invb, np.sin(2 * np.pi * pts["ph"][selb]))
    phb_ = (np.angle(zb) / (2 * np.pi)) % 1; brb = ukb // tmax; labeled = np.where(lab != 0)[0]
    def pi_diff(L):
        ia = np.isin(brb, labeled[L[labeled] > 0]); iv = np.isin(brb, labeled[L[labeled] < 0])
        if ia.sum() < 50 or iv.sum() < 50:
            return np.nan
        return harmonic(spb[ia], phb_[ia])[1] - harmonic(spb[iv], phb_[iv])[1]
    obs = pi_diff(lab); nulld = []
    for _ in range(a.n_null):
        L = lab.copy(); L[labeled] = rng.permutation(lab[labeled]); nulld.append(pi_diff(L))
    nulld = np.array(nulld); nulld = nulld[np.isfinite(nulld)]
    p_perm = float((np.sum(nulld >= obs) + 1) / (len(nulld) + 1)) if np.isfinite(obs) and len(nulld) else np.nan
    print(f"PI(artery) - PI(vein) = {obs:+.3f}; branch-label permutation p (one-sided) = {p_perm:.4f}", flush=True)
    puls["artery_minus_vein_PI"] = float(obs); puls["p_branch_permutation"] = p_perm

    summary = dict(params=vars(a), n_points=int(len(pts["pos"])), centreline_voxels=int(len(cl)),
                   forest=dict(nodes=M.number_of_nodes(), trees=nx.number_connected_components(M), branches=len(paths)),
                   branches_oriented=int((s_all != 0).sum()),
                   split_half_branch_sign_agreement=float((s1[both] == s2[both]).mean()) if both.any() else None,
                   n_split_half_branches=int(both.sum()), junctions=jc,
                   impossible_fraction=imp, impossible_fraction_null=float(np.nanmean(null_imp)), p_impossible=p_imp,
                   tree_purity=pur, n_trees_multi=n_multi, tree_purity_null=float(np.nanmean(null_pure)), p_purity=p_pur,
                   split_half_junction_agreement=sh_agree, n_split_half_junctions=len(typed),
                   labels=dict(artery=int((lab > 0).sum()), vein=int((lab < 0).sum()), unlabelled=int((lab == 0).sum()),
                               artery_mm=float(blen[lab > 0].sum()), vein_mm=float(blen[lab < 0].sum()), unlabelled_mm=float(blen[lab == 0].sum())),
                   pulsatility=puls)
    (O / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    np.savez_compressed(O / "graph.npz", xyz=xyz.astype(np.float32),
                        nodes=np.array(list(M.nodes()), np.int32),
                        edges=np.array(list(M.edges()), np.int32).reshape(-1, 2),
                        path_ptr=np.cumsum([0] + [len(p) for p in paths]).astype(np.int32),
                        path_nodes=np.concatenate(paths).astype(np.int32), branch_sign=s_all.astype(np.int8),
                        branch_label=lab.astype(np.int8), branch_len_mm=blen.astype(np.float32),
                        junction_nodes=np.array(list(jt), np.int32), junction_cluster=np.array([[n, c] for n, c in clus.items()], np.int32).reshape(-1, 2),
                        junction_type=np.array([jt[n] for n in jt]), density_mip_xz=D.sum(1).astype(np.float32), lo=lo, h=h)
    print("wrote", O, flush=True)


if __name__ == "__main__":
    main()
