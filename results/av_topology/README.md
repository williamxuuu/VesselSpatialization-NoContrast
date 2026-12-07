# Artery/vein labels from flow direction and branching (ULM tracks, full session)

**Question.** Per-segment heartbeat pulsatility cannot separate arteries from veins: a 0.5 mm segment has a median of 23
bubble passes, and its pulsatility index (PI) noise floor is 2·CV·√(π/n) ≈ 0.28, which equals the measured control value.
Reaching p < 0.01 in a single segment would take 300–9,000 passes. Flow *direction* needs far fewer passes. Arteries
split (one branch flows into a junction, two or more flow out) and veins merge, so branching topology can label vessels
without the heartbeat.

**Method** (`scripts/av_topology.py`). All 489k track points from 48k tracks in 216 recordings (high-motion recordings
excluded) are voxelised at 0.2 mm and smoothed (σ = 1 voxel). Centrelines are voxels where density peaks across the local
flow direction ("ridge" method). They are linked into a minimum spanning forest, and spurs shorter than 1 mm are pruned.
Junctions joined by a branch shorter than 1.5 mm are merged, so a vessel crossing appears as one 2-in/2-out node that is
left unlabelled. Each branch is oriented by a sign test over the passes that run along it (p < 0.01, at least 10 passes).
Branches touching diverging junctions are labelled artery, and branches touching converging junctions are labelled vein.

**Independent check.** Labels use flow direction only. Heartbeat pulsatility is then pooled over all passes on
artery-labelled versus vein-labelled branches and compared with a branch-label permutation test.

## Results (defaults: ridge centrelines, mask threshold 2 points/voxel)

| | value |
|---|---|
| Branches oriented | 62 / 69; split-half sign agreement **100%** (55 branches) |
| Junctions | 4 diverging, 2 converging, 0 impossible (all-in/all-out), 2 unresolved |
| Labelled length | artery 12 branches / 42 mm, vein 4 / 35 mm, unlabelled 53 / 283 mm |
| Pulsatility, artery-labelled | PI **0.249** [0.176, 0.326], 1,660 passes, p = 1e-10 (control 0.023) |
| Pulsatility, vein-labelled | PI **0.052** [0.012, 0.135], 1,959 passes, p = 0.39 (control 0.058) |
| Pulsatility, unlabelled | PI 0.054 [0.038, 0.070], 46,346 passes |
| Artery − vein PI | **+0.179**, branch-permutation p = **0.041** (one-sided) |

![labelled vessel graph](graph.png)

## Method comparison: ridge centrelines vs skimage 3D skeleton

| Centrelines | Mask threshold | Artery / vein branches | PI(artery) − PI(vein) | Permutation p |
|---|---|---|---|---|
| ridge | 0.5 | 24 / 16 | +0.028 | 0.18 |
| **ridge** | **2 (default)** | 12 / 4 | **+0.179** | **0.043** |
| ridge | 4 | 5 / 3 | +0.117 | 0.016 |
| skeleton | 0.5 | 39 / 12 | −0.038 | 0.58 |
| skeleton | 2 | 15 / 1 | −0.077 | 0.62 |
| skeleton | 4 | 19 / 10 | −0.050 | 0.87 |
| skeleton | 6 (σ 1.5) | 10 / 8 | +0.021 | 0.41 |

Ridge labels give arteries higher pulsatility at every threshold. Skeleton labels get the sign wrong in 3 of 4 settings.
The binary mask merges neighbouring vessels, and the skeleton then turns contacts and crossings into false junctions.
Every skeleton tree with two or more typed junctions mixed diverging and converging junctions.

## Caveats

- **Small numbers.** The default labels rest on 6 typed junctions and 16 labelled branches. Only 77 of 360 mm of
  centreline is labelled.
- **Multiple comparisons.** The default threshold was chosen after trying three ridge thresholds. Bonferroni over those
  three gives p ≈ 0.12 for the default and 0.05 for threshold 4. The direction of the effect is consistent across all
  three.
- **Tree purity is untestable here.** Only one tree has two or more typed junctions. In a correct graph, every junction
  in a tree would have the same type.
- **Geometry.** Elevation planes are 0.53 mm apart, versus 0.19 mm in-plane, and many vessels run along elevation. Few
  true bifurcations fall inside the field of view, so most vessels are unbranched segments that topology cannot label.
- **What is solid.** Per-branch flow direction is fully reproducible across session halves. It is a reliable input for
  any labelling that adds an anatomical prior, such as which named vessels these are given the probe position.
