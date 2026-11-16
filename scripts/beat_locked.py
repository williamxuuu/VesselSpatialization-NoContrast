"""Per-recording beat-locked (cardiac-phase) local motion maps. Resumable, time-boxed, shardable.

    python work/beat_locked.py --features work/features --phase work/beat_phase.npz --out work/beatlocked --budget 140 --shard 0 --nshards 3
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vsnc import per_recording as pr
from vsnc.cardiac import remove_affine

ap = argparse.ArgumentParser()
for k in ("--features", "--phase", "--out"):
    ap.add_argument(k, required=True)
ap.add_argument("--budget", type=float, default=140); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
a = ap.parse_args(); t0 = time.time()
F, O = Path(a.features), Path(a.out); O.mkdir(parents=True, exist_ok=True)
cfg = json.loads((F / "acq_config.json").read_text()); g = np.load(F / "grid.npz")
z_mm, x_mm = g["z_m"] * 1e3, g["x_m"] * 1e3
um = cfg["speed_of_sound_m_s"] / (4 * np.pi * cfg["tx_freq_hz"]) * 1e6
P = np.load(a.phase); acqs = P["acq"]
done = 0
for i, acq in enumerate(acqs):
    if i % a.nshards != a.shard or (O / f"bl_{acq:03d}.npz").exists():
        continue
    if time.time() - t0 > a.budget:
        break
    z = np.load(F / f"acq{acq:03d}.npz")
    feat = {"tis_dphase": z["tis_dphase"]} if "tis_dphase" in z.files else {"tis_lag1": z["tis_lag1"]}
    d = pr.recording_displacement(feat, um, (5, 5))
    d = pr._detrend(d)
    gmean = d.reshape(d.shape[0], -1).mean(1)
    loc = remove_affine(d, z_mm, x_mm)
    out = {}
    for name, ph in (("beat", P["phase"][i]), ("ctrl", P["phase_ctrl"][i])):
        ok = np.isfinite(ph)
        n = ok.sum()
        for h in (1, 2):
            w = np.zeros(len(ph), np.complex64); w[ok] = np.exp(-2j * np.pi * h * ph[ok])
            out[f"{name}_h{h}"] = ((2.0 / max(n, 1)) * np.tensordot(w, loc, axes=([0], [0]))).astype(np.complex64)
            out[f"{name}_g{h}"] = complex((2.0 / max(n, 1)) * np.dot(w, gmean))
        out[f"{name}_nvalid"] = int(n)
    np.savez(O / f"bl_{acq:03d}.npz", acq=acq, **out)
    done += 1
left = sum(1 for i, acq in enumerate(acqs) if i % a.nshards == a.shard and not (O / f"bl_{acq:03d}.npz").exists())
print(json.dumps(dict(done=done, remaining_this_shard=left, seconds=round(time.time() - t0))))
