# 3D: the full volume under the probe

The 2D analyses repeated on the whole volume under the probe's 8 element rows: 25 elevation planes (−6 to +6 mm) ×
154 depths × 161 lateral positions, 209 recordings (7 excluded for motion, as in 2D). Volumes were beamformed on a GPU
by `scripts/process_3d.py` and reduced here by `scripts/analyze_3d.py`.

Pulsatile flow replicates in 3D. Tissue motion still does not locate the vessels: the tissue pulse is only weakly
(and not significantly) stronger where blood pulses. The forward model gains nothing over misplaced vessel maps, and
a direct held-out localization test is at chance.

![3D results](volume_3d.png)

Numbers: `summary.json`. Projections behind the figure: `projections.npz`.

## Results

| | 3D | 2D |
| --- | --- | --- |
| Voxels with heartbeat-locked blood velocity, $p < 0.001$ | 23% (control rhythm 0.1%) | 27% |
| Split-half reproducibility of flow pulsation | $r = 0.83$ (control 0.06) | $r = 0.84$ |
| Vessels (consistent flow or bubble brightness, ≥ 2 mm³) | 16, 8.8% of the volume | 10 |
| Tissue pulse power, pulsatile region − far (vs shifted maps) | +0.17 / +0.13 µm², $p = 0.086$ / $0.129$ | $p = 0.011$ / $0.037$ |
| Forward model, held-out $R^2$ gain (vs shifted maps) | +0.0013 vs +0.0059, $p = 0.93$ | $p = 0.70$ |
| Localization from tissue alone, AUC (vs shifted maps) | 0.52–0.65, $p = 0.15$–$0.49$ | source scan at chance |
| Stronger clutter filter (SVD 96–180) power pulsation, $p < 0.001$ | 97% of voxels (control 0.002%), halves $r = 0.60$ | |

## Localization test

Each voxel is scored by the amplitude of its heartbeat-locked tissue motion from one half of the session, with a cubic
spatial trend removed and 1 mm Gaussian smoothing. The score is compared with blood-derived maps built from the other
half only:

- **pulsatile flow:** Rayleigh $p < 10^{-4}$;
- **vessels:** mean flow at least 2 mm/s or bubble brightness at least 2 dB, components at least 2 mm³.

The test runs in both directions. The AUC is compared with the same target map shifted 3–12 mm to 200 locations, and
the control rhythm is run through the same steps.

| Tissue → blood | Target | AUC | Shifted median [95%] | $p$ | Top-5% precision vs base rate |
| --- | --- | --- | --- | --- | --- |
| first → second | pulsatile flow | 0.556 | 0.526 [0.638] | 0.41 | 0.110 vs 0.119 |
| first → second | vessels | 0.517 | 0.512 [0.612] | 0.49 | 0.074 vs 0.115 |
| second → first | pulsatile flow | 0.654 | 0.502 [0.678] | 0.15 | 0.107 vs 0.076 |
| second → first | vessels | 0.579 | 0.507 [0.618] | 0.16 | 0.094 vs 0.096 |

The tissue pulse map (panel I) is made of large, smooth blobs. Shifted vessel maps often overlap these blobs as well
as the real map does, so the AUC null distribution is wide. The weak average excess near pulsing blood does not give a
voxel-level map.

## Is the stronger-filter signal bubble residue?

`scripts/check_bubble_residue.py` compares, across the 209 recordings, the mean stronger-filter power (SVD 96–180)
inside vessels with the bubble-dominated blood power, adjusting for each recording's tissue energy (SVD 1–24). A slope
of 1 means the band rises and falls with the bubbles; a slope of 0 means it is independent of them. Bubble power varied
by 3.7 dB across recordings (5th–95th percentile), enough to decide.

- **Vessels:** slope 0.41 ± 0.03 (0.43 unadjusted); per vessel 0.21–0.75, median 0.47 (17 vessels).
- **Far from vessels:** slope 0.11 ± 0.01.
- **Reading:** the stronger-filter signal partly follows bubble concentration. Inside vessels it is partly bubble
  residue, so its heartbeat pulsation cannot be attributed to red blood cells.
- **Noise-floor adjustment is invalid.** Adjusting also for the highest SVD components (181–240) gives a slope of
  0.04. Those components track bubble power across recordings ($r = 0.69$), so adjusting for them removes the effect
  being tested. That value is kept in `bubble_residue.json` only as a labelled, biased sensitivity check.

![Bubble residue](bubble_residue.png)

## Notes

- **Float16 overflow.** The first run stored the heartbeat-locked band power (`band_*_h1`) as float16. Thirty-seven
  of about 536 million values exceeded the float16 maximum (65504) and were saved as infinite. The analysis skips
  non-finite values per voxel and lists the count in `summary.json` (`nonfinite_values_skipped`). This changes only the
  stronger-filter section. `process_3d.py` now saves these fields as float32.
- **Cost.** About 6.5 A100-hours for 216 recordings (8 array tasks). Each recording needs about 2 s of GPU time; the
  rest is streaming the raw data (about 475 MB per recording).
