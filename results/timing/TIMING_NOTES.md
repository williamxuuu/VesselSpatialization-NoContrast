# Pulse-timing maps (Nov 16, 2026)

**Short answer:** each spot of tissue has a stable pulse *timing* (up to ~±10 ms earlier or later than the
slice average), and that map repeats across the 4 minutes. But timing does not single out vessels any better
than amplitude did. Vessel tests are not significant, and timing alone locates vessels at about chance once broad
patterns are removed.

Figure: `timing.png`. Numbers: `timing_summary.json`. Code: `scripts/analyze_timing.py` (reuses the
beat-locked coefficients; no new data).

## Method

The beat-locked local-motion coefficient of each recording is rotated so the whole-slice pulse is real.
The part a quarter cycle ahead of the pulse (imaginary part) is, for small delays, 2π f τ A, so

    lead (ms) ≈ quadrature amplitude / (2π f A) × 1000,

with A = the slice-average pulse amplitude (4.47 µm at the heart rate; 1 µm of quadrature ≈ 28 ms).
Positive = pulses earlier than the slice average. Bulk translation and uniform strain are removed first,
so a uniform travelling delay across the slice is not included.

## Results (209 recordings; vessel tests on recordings 22–215, broad pattern > 3 mm removed)

| | Fundamental (75 bpm) | 2nd harmonic | Fake 0.6 s rhythm |
| --- | --- | --- | --- |
| Map agreement, first vs second half of the 4 min | r = 0.60 | r = 0.33 | r = −0.43 |
| On vessels − elsewhere | +1.1 ms, p = 0.32 | −0.7 ms, p = 0.16 | ~0 |
| 1–2 mm ring − elsewhere | +1.4 ms, p = 0.05 | +0.3 ms, p = 0.27 | ~0 (one p = 0.02, see below) |
| Above − below vessels | −1.9 ms, p = 0.16 | −0.2 ms, p = 0.36 | ~0 |

How well timing alone picks out vessel/ring pixels (AUC, 0.5 = chance): 0.63 as measured, **0.54 with the
broad pattern removed** (amplitude gave 0.57).

The control run also produced one p = 0.02 (ring, 2nd harmonic) from a rhythm that has no physiological
meaning, a reminder that with this many tests, single p-values around 0.02–0.05 are expected by chance.

## Interpretation

- The timing pattern is physiological and stable, but it is organised at the scale of several mm, not around
  the vessel blobs in this slice.
- Likely reasons are the same as for amplitude: one slice, motion along the beam only, an answer key that
  mixes arteries and veins, and only a few-ms differences against a ~800 ms beat.
- Timing would be most informative in 3D with an arteries-only answer key (ULM flow pulsatility), where
  the pulse wave's path through the arterial tree can be followed.
