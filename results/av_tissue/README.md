# Contrast-free spatialization against the ULM artery/vein answer key

**Question.** The 3D analysis (`results/3d`) found that heartbeat-locked tissue motion does not locate vessels. Its
target maps were Doppler "pulsatile flow" voxels (23% of the volume) and a vessel map that mixed arteries and veins. If
arteries drive the tissue pulse and veins do not, that mixing would hide a real signal. Here the answer key is the ULM
vessel graph from `results/av_topology`: 69 centreline branches with flow direction, of which 12 are labelled artery
and 4 vein.

**Method** (`scripts/av_tissue.py`). Tissue maps are the 3D heartbeat-locked tissue fields from 209 recordings, reduced
as in `analyze_3d.py`: rotated by the global pulse, per-half means, cubic trend removed. Tubes of 0.6 mm and rings of
1–2 mm are drawn around artery, vein and all centrelines. Tissue pulse power is the unbiased cross-half product,
compared with far tissue (more than 3 mm from any vessel). The null is the same tube shifted 3–12 mm to 200 locations.
Artery minus vein is also tested by permuting labels across branches. For localization, tissue amplitude from one half
ranks voxels, scored by AUC against shifted tubes. Everything is repeated with the control rhythm.

## Results

| | value |
|---|---|
| Registration, ULM track density vs 3D bubble power | r = 0.67 at zero shift (best of ±2 × ±8 × ±8 voxel shifts) |
| Tissue pulse power, artery tube − far | −0.15 µm² (shifted median −0.02), p = 0.68 |
| Tissue pulse power, vein tube − far | +0.11 µm², p = 0.37 |
| Tissue pulse power, all-vessel tube − far | +0.004 µm², p = 0.33 |
| Rings 1–2 mm (artery / vein / all) | p = 0.62 / 0.15 / 0.34 |
| Artery − vein tube | −0.11 µm², label-permutation p = 0.62 |
| Localization AUC, all vessels (first / second half) | 0.512 / 0.518 vs shifted 95th percentile 0.586 / 0.596; p = 0.46 / 0.43 |
| Localization AUC, arteries | 0.512 / 0.466, p = 0.55 / 0.57 |
| Localization AUC, veins | 0.660 / 0.620, p = 0.11 / 0.29 |

## Reading

- **Tissue motion does not mark vessels.** Even with a sharper, independently derived vessel map, the tissue pulse is no
  stronger in or around vessels than far away. The best-powered test, all 69 branches (14,456 voxels), sits at chance.
- **No artery-vs-vein difference in tissue motion.** If anything the sign is reversed (vein tubes higher), but nothing
  is significant.
- **Power.** The artery and vein tubes are small (1,230 and 1,510 voxels). Their shifted-tube 95th percentile is about
  AUC 0.66–0.72, so only a strong effect would have been detected there. The all-vessel test would have detected an AUC
  of about 0.59.
- **Consistent with `results/3d`.** The heartbeat-locked tissue amplitude map is dominated by large, smooth patterns
  that do not follow vessel geometry at this resolution.
