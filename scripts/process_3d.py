"""3D processing of each recording on a GPU: beamform the volume, split tissue / blood by SVD, and save heartbeat-locked
maps. The 3D counterpart of the 2D pipeline (cardiac gating, pulsatile flow, and the stronger-clutter-filter test).

Per recording and voxel (elevation y x depth z x lateral x), saved as float16 to work/3d/vol_NNN.npz:

  tissue motion (Kasai displacement of the SVD tissue part, bulk translation + uniform strain removed)
    tis_{beat,ctrl}_h1     heartbeat-locked / control-locked fundamental (um, complex)
    tis_{beat,ctrl}_g1     the same for the volume-mean pulse (scalar)
  blood (all SVD components after the tissue cutoff)
    vel_mean               mean axial blood velocity (mm/s)
    vel_{beat,ctrl}_h1     its heartbeat-locked / control-locked fundamental (mm/s, complex)
    pd_mean, pd_med        mean and median blood power
  stronger clutter filter (SVD band 96-180, which drops the strongest bubble components)
    band_mean, band_med    mean and median power in the band
    band_{beat,ctrl}_h1    heartbeat-locked / control-locked fundamental of that power (complex)

Resumable; parallelise across GPUs or array-job tasks with --start/--stop/--step (or --task/--ntasks).

    python -I scripts/process_3d.py configs/3d.toml --phase assets/beat_phase.npz --out work/3d
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vsnc.beamform3d import VolumeBeamformer, make_volume_grid  # noqa: E402
from vsnc.io import UltratraceSource, load_config, preprocess_angle  # noqa: E402


def smooth_c(c: torch.Tensor, k) -> torch.Tensor:
    """Box-smooth a complex (F, Y, Z, X) tensor over (y, z, x) with kernel k, edges normalised."""
    pad = tuple(v // 2 for v in k)
    def box(r):
        num = Fn.avg_pool3d(r[:, None], k, stride=1, padding=pad, count_include_pad=False)
        return num[:, 0]
    return torch.complex(box(c.real.contiguous()), box(c.imag.contiguous()))


def lock(q: torch.Tensor, ph: np.ndarray) -> torch.Tensor:
    """Fundamental of q (n, ...) at cardiac phase ph (n,), frames with an undefined phase skipped."""
    ok = np.isfinite(ph); n = int(ok.sum())
    w = torch.as_tensor(np.exp(-2j * np.pi * ph[ok]).astype(np.complex64), device=q.device)
    qv = q[torch.as_tensor(ok, device=q.device)]
    return (2.0 / max(n, 1)) * torch.tensordot(w, qv.to(torch.complex64), dims=([0], [0]))


def remove_affine(d: torch.Tensor, grid) -> torch.Tensor:
    """Per frame, subtract the best-fit a + b z + c x + e y over the volume (bulk translation + uniform strain)."""
    Y, Z, X = np.meshgrid(grid.y_m, grid.z_m, grid.x_m, indexing="ij")
    A = torch.as_tensor(np.stack([np.ones(X.size), Z.ravel(), X.ravel(), Y.ravel()], 1), dtype=torch.float64, device=d.device)
    pinv = torch.linalg.pinv(A)
    flat = d.reshape(d.shape[0], -1).to(torch.float64)
    return (flat - (flat @ pinv.T) @ A.T).reshape(d.shape).to(torch.float32)


def detrend(d: torch.Tensor) -> torch.Tensor:
    n = d.shape[0]
    t = torch.arange(n, dtype=torch.float32, device=d.device) - (n - 1) / 2
    flat = d.reshape(n, -1)
    slope = (t @ flat) / (t @ t)
    return (flat - flat.mean(0) - t[:, None] * slope[None]).reshape(d.shape)


def process(B: torch.Tensor, shape, grid, cfg, conf, ph_beat, ph_ctrl) -> dict:
    """B: (voxels, frames) beamformed, angles compounded."""
    F = B.shape[1]; Yn, Zn, Xn = shape
    fs = cfg["frame_rate_hz"]; um = cfg["speed_of_sound_m_s"] / (4 * np.pi * cfg["tx_freq_hz"]) * 1e6
    k_t = conf["clutter"]["svd_tissue_components"]; b0, b1 = conf["clutter"]["strong_band"]
    sm = tuple(conf["motion"]["smooth_vox"])
    # SVD via the frames x frames Gram matrix: B = U S V^H, B^H B = V S^2 V^H
    # (double precision: tissue is ~50-60 dB stronger than blood, and the Gram matrix squares that ratio)
    G = torch.zeros((F, F), dtype=torch.complex128, device=B.device)
    for p0 in range(0, B.shape[0], 65536):
        blk = B[p0:p0 + 65536].to(torch.complex128)
        G += blk.conj().T @ blk
    evals, V = torch.linalg.eigh(G)
    V = V.flip(1).to(torch.complex64)
    out = {"svals": torch.sqrt(evals.flip(0).clamp(min=0)).cpu().numpy().astype(np.float32)}
    proj = lambda a, b: (B @ V[:, a:b]) @ V[:, a:b].conj().T  # noqa: E731

    # tissue motion
    tis = proj(0, k_t).T.reshape(F, Yn, Zn, Xn)
    lag = smooth_c(tis[:-1].conj() * tis[1:], sm); del tis
    d = torch.zeros((F, Yn, Zn, Xn), dtype=torch.float32, device=B.device)
    d[1:] = torch.cumsum(torch.angle(lag) * um, 0); del lag
    d = detrend(d)
    g = d.reshape(F, -1).mean(1)
    loc = remove_affine(d, grid); del d
    for name, ph in (("beat", ph_beat), ("ctrl", ph_ctrl)):
        out[f"tis_{name}_h1"] = lock(loc, ph)
        out[f"tis_{name}_g1"] = complex(lock(g, ph).cpu())
    del loc

    # blood
    blood = proj(k_t, F).T.reshape(F, Yn, Zn, Xn)
    r = smooth_c(blood[:-1].conj() * blood[1:], sm)
    vel = torch.angle(r) * um * fs * 1e-3; del r
    out["vel_mean"] = vel.mean(0)
    for name, ph in (("beat", ph_beat), ("ctrl", ph_ctrl)):
        out[f"vel_{name}_h1"] = lock(vel, ph[1:])
    del vel
    p = blood.abs() ** 2; del blood
    out["pd_mean"], out["pd_med"] = p.mean(0), p.median(0).values; del p

    # stronger clutter filter: SVD band b0-b1
    pb = proj(b0, b1).T.reshape(F, Yn, Zn, Xn).abs() ** 2
    out["band_mean"], out["band_med"] = pb.mean(0), pb.median(0).values
    for name, ph in (("beat", ph_beat), ("ctrl", ph_ctrl)):
        out[f"band_{name}_h1"] = lock(pb, ph)
    del pb
    return out


def to_disk(out: dict) -> dict:
    res = {}
    for k, v in out.items():
        if isinstance(v, torch.Tensor):
            v = v.cpu().numpy()
            if np.iscomplexobj(v):
                dt = np.float32 if k.startswith("band_") else np.float16   # band power fundamentals exceed the float16 range (65504)
                res[k + "_re"], res[k + "_im"] = v.real.astype(dt), v.imag.astype(dt)
            elif k.startswith(("pd_", "band_")) and not k.endswith("_h1"):
                res[k] = np.log10(np.maximum(v, 1e-30)).astype(np.float16)       # log10 power (dynamic range)
            else:
                res[k] = v.astype(np.float16)
        else:
            res[k] = v
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("--phase", default="assets/beat_phase.npz"); ap.add_argument("--out", default="work/3d")
    ap.add_argument("--start", type=int, default=0); ap.add_argument("--stop", type=int, default=216); ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--task", type=int, help="array-job task index (overrides --start/--step)"); ap.add_argument("--ntasks", type=int, default=1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.task is not None:
        a.start, a.step = a.task, a.ntasks
    conf = load_config(a.config); d = conf["data"]
    O = Path(a.out); O.mkdir(parents=True, exist_ok=True)
    src = UltratraceSource(d["url"], d["user_agent"], d.get("local_cache") or None)
    cfg = src.config(); grid = make_volume_grid(cfg, conf["volume"])
    P = np.load(a.phase); row = {int(v): i for i, v in enumerate(P["acq"])}
    (O / "grid.npz").exists() or np.savez(O / "grid.npz", x_m=grid.x_m, y_m=grid.y_m, z_m=grid.z_m)
    (O / "acq_config.json").exists() or (O / "acq_config.json").write_text(json.dumps(cfg, default=float, indent=1))
    print(f"grid {grid.shape} = {np.prod(grid.shape):,} voxels on {a.device}", flush=True)
    bf = None
    for acq in range(a.start, a.stop, a.step):
        dest = O / f"vol_{acq:03d}.npz"
        if dest.exists():
            continue
        t0 = time.time()
        shape = src.iq_shape(acq)
        if bf is None:
            txd, txde = src.read_meta(acq)
            bf = VolumeBeamformer(cfg, grid, txd, txde, shape, device=a.device, sign=conf["volume"].get("sign", 1),
                                  chunk_bytes=float(conf["volume"].get("chunk_gb", 2.0)) * 1e9)
        B = None
        for k in range(shape[1]):
            B = bf.add_angle(B, k, preprocess_angle(src.read_angle(acq, k), cfg["mean_subtract_channels"]))
        t_bf = time.time() - t0
        with torch.no_grad():
            out = process(B, grid.shape, grid, cfg, conf, P["phase"][row[acq]].astype(float), P["phase_ctrl"][row[acq]].astype(float))
        del B
        tmp = O / f"vol_{acq:03d}.tmp.npz"; np.savez(tmp, acq=acq, **to_disk(out)); tmp.rename(dest)
        if a.device.startswith("cuda"):
            torch.cuda.empty_cache()
        print(f"[done] acq {acq}: {time.time() - t0:.0f}s (read + beamform {t_bf:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
