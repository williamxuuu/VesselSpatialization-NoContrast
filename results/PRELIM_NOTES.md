# Preliminary heartbeat check: recordings 0–24 (Nov 16, 2026)

**Short answer:** the discarded tissue signal contains a heartbeat-like ~75 bpm rhythm at the scale of
a few micrometres. In this first 2D slice it does **not** yet show vessel-specific local pulsation above a
matched noise control, and it does not track the bubble map. So: feasible enough to keep going; not yet
evidence for the vessel-mapping claim.

Figures: `prelim_acq00-21_capped_heartbeat.png`, `prelim_acq00-21_capped_maps.png`. Numbers:
`prelim_acq00-21_capped_summary.json`.

## What was run

- Recordings 0–24 streamed from Aleph's public file; features extracted on 2 CPU cores (~80 s per recording,
  ~50 MB of features each).
- **Main analysis uses recordings 0–21 (25.0 s).** The joins after recordings 21, 22 and 23 decorrelate far
  more than anything inside a recording (|ρ| = 0.87–0.94 vs ≥ 0.94 even at 120-frame lags), which looks
  like a motion event, so 22–24 are excluded for now.
- **Gaps:** most joins look like 15–95 ms of dead time. Four joins (after 3, 6, 10, 15) were estimated at
  210–535 ms. Those estimates come from matching decorrelation to an *average* within-recording curve,
  and fast motion at the join inflates them, so the main run caps every gap at 100 ms.

## Q1 — Is there a heartbeat in the tissue the ULM pipeline discards?

| Measure | Result |
| --- | --- |
| Spectral peak, deep depth bands (0.6–2.5 Hz) | **1.25 Hz = 75 bpm**, 8.0× the band median |
| Same peak if gaps are all set to the median gap | 1.25 Hz, 9.0× median |
| Same peak with the raw (uncapped) gap estimates | 1.13 Hz = 68 bpm, 4.2× median |
| Beat detector (sharp upward velocity transients) | 29 beats; median interval 0.74 s (IQR 0.61–0.99 s) |
| Beat-locked average | single smooth pulse, ~3–4 µm peak-to-peak, larger with depth |
| Second harmonic | weak (1.1× median) |
| Slow rhythm | 0.125 Hz (≈ 7.5/min); could be breathing, but the window is short |

Interpretation: a heart-rate rhythm is plausibly present. Its exact frequency depends on how the
recordings are stitched in time, the beat detector has false positives (the 0.45–0.6 s intervals), and the
second harmonic is weak. Not yet conclusive on its own.

## Q2 — Does heartbeat-locked *local* motion line up with vessels?

After removing bulk motion and uniform strain (a best-fit plane per time point):

| Map (median over the slice) | Amplitude |
| --- | --- |
| Heartbeat-locked (1.25 Hz + 2.5 Hz) | 0.389 µm |
| Matched control (±0.15 Hz beside each harmonic) | 0.387 µm |
| Total motion at heart rate, including bulk | 1.34 µm |

| Spearman ρ with bubble power map | Heartbeat-locked | Control |
| --- | --- | --- |
| raw | 0.07 | 0.02 |
| controlling for B-mode brightness | 0.10 | 0.05 |

Interpretation: almost all heartbeat-locked motion in this slice is bulk or smooth (it disappears with the
plane fit), and what's left is at the noise floor. No meaningful spatial relation to bubble power yet.

**Correction from the first pass:** an earlier version used a control *between* harmonics (1.5× and 2.5× the
heart rate). Motion power falls with frequency, so that control was biased low and made the heartbeat
look ~2× stronger than noise. The matched control removes that bias.

## What limits this, and next steps

1. **Timing.** The heartbeat analysis depends on stitching 1.08 s recordings with uncertain gaps. Next:
   estimate each gap from the local motion just before and after the join, not an average curve, and
   use beat-triggered averaging, which tolerates heart-rate variability and gaps.
2. **Signal-to-noise.** 25 s gives about 30 beats. All 216 recordings (~4 min) give ~10× more; noise should
   drop by roughly √10.
3. **Geometry.** One 2D slice, 1.25 × 1.0 mm smoothing. Next: average over elevation planes, or go to 3D
   on a GPU.
4. **Feature.** Amplitude is the crudest choice. Pulse *arrival time* (phase relative to the global pulse)
   and upstroke sharpness are more vessel-specific.
5. **Ground truth.** Compare with the official ULM track map (needs GPU beamforming), not SVD power Doppler.
6. **Validation.** Beamformer not yet checked against Aleph's `mach` output; the fixed SVD cutoff may
   leak bubbles into "tissue".
