# Forward model: do the major vessels explain the heartbeat motion? (Nov 16, 2026)

**Short answer:** partly, at the edge of significance, and not yet enough to call it vessel mapping.
A vessel map built from the bubble data predicts a little of the held-out heartbeat motion map, beyond a smooth
trend. That prediction beats the same map shifted to wrong places (p = 0.02), but only marginally beats the
vessels scrambled within the central region (p = 0.065). The fake rhythm gives nothing. The signal lives in a
broad (4–8 mm) push around the vessels; the near field (≤ 2 mm) alone is not significant. Going the other way,
motion alone ranks the major-vessel pixels high (AUC 0.75–0.77 in each held-out half), but vessel-shaped masks
placed at random reach about 0.56 with wide spread, so p ≈ 0.15–0.19. **Not verified:** motion-based mapping of
the major vessels is not established on this 2D slice.

Figure: `forward.png`. Numbers: `forward_summary.json`. Code: `scripts/analyze_forward.py`, `vsnc/forward.py`
(reuses the Plan A beat-locked coefficients; no new data).

## Why the forward direction

Recovering vessels from motion is ill-posed, because each vessel's push spreads millimetres into the tissue and
pushes from many vessels add up. The forward question is well-posed: given where the vessels are, does a physical
model of their pulsation predict the measured motion better than chance?

## Method

1. **Major vessels (sources).** Bubble power smoothed at 0.5 mm, minus a 3 mm local background computed only inside
   the imaged region. Blobs ≥ 2 dB above background and ≥ 1 mm² → 6 major vessels (panel A). Source strength = the
   excess in dB.
2. **Kernels.** Each source pushes the tissue through
   - a drag kernel $e^{-r/L}$ (tissue moving with the vessel), and
   - an expansion kernel $\dfrac{\Delta z}{r^2 + r_0^2}\, e^{-r/L}$, the up/down part of a vessel swelling
     (tissue above moves up, below moves down), with $r_0 = 0.5$ mm,
   
   with $L \in \{0.5, 1, 2, 4, 8\}$ mm.
3. **Target.** The in-step (real) part of the beat-locked local motion map, averaged over recordings.
4. **Held-out fit.** Fit on the first half of the recordings in time and score on the second, and the reverse.
   The two kernel scales are chosen on the training half only. A cubic polynomial in depth and lateral position
   is always fitted too, so a generic smooth pattern (e.g. the centre moving more) cannot be credited to vessels.
   Score = held-out $R^2$ gain over the polynomial alone.
5. **Nulls.** The same procedure, kernel choice included, run on 200 vessel maps moved to wrong places:
   (a) the whole map shifted 3–12 mm; (b) each vessel moved independently to a random spot in the central region
   (the stricter control, since the real vessels are central). The fake 0.6 s rhythm is run through everything.
6. **Inverse.** Using only motion, scan candidate source points every ~1 mm and score how well one source there
   explains the held-out map (matched filter, kernel shape from the other half). Then measure how well that score
   separates major-vessel pixels from pixels > 2 mm from any vessel (AUC), against 1,000 shifted vessel masks.

## Results (209 recordings after motion QC)

| | Heartbeat | Heartbeat, near field only (L ≤ 2 mm) | Fake 0.6 s rhythm |
| --- | --- | --- | --- |
| Held-out $R^2$ gain over smooth trend | +0.024 | +0.011 | −0.013 |
| Shifted maps: median, p | +0.013, **p = 0.020** | +0.005, p = 0.21 | −0.021, p = 0.38 |
| Scrambled vessels: median, p | +0.010, p = 0.065 | +0.004, p = 0.19 | −0.020, p = 0.35 |
| Kernels chosen (both folds) | drag 8 mm, expansion 4 mm | — | inconsistent |

The gain is small in absolute terms: the half-data maps are noisy (first vs second half r ≈ 0.66), so most
pixel-level variance is noise.

**Per vessel** (drag kernel, pulse amplitude at the vessel, first half / second half, µm):

| # | Depth, lateral (mm) | Area (mm²) | 1st half | 2nd half | Fake rhythm |
| --- | --- | --- | --- | --- | --- |
| 1 | 20.8, −4.0 | 2.2 | +1.67 | +1.80 | ~0 |
| 2 | 22.6, +17.0 | 5.9 | +0.56 | −1.40 | ~0 |
| 3 | 27.4, +1.0 | 4.4 | +1.36 | +0.36 | ~0 |
| 4 | 30.0, −2.3 | 6.2 | −0.21 | +0.70 | ~0 |
| 5 | 31.0, +6.0 | 11.1 | +0.11 | +0.92 | ~0 |
| 6 | 38.0, +8.5 | 1.4 | +1.12 | +2.29 | ~0 |

Vessels 1 and 6 pulse consistently in both halves; 2 (near the image edge) flips sign. Agreement across the two
halves is weak (r = 0.34). Broad kernels from neighbouring vessels overlap, so individual amplitudes trade off
against each other.

**Inverse (motion only):**

| | AUC, major vessels vs > 2 mm away | Shifted masks median | p |
| --- | --- | --- | --- |
| Heartbeat, scored on 2nd half | 0.77 | 0.57 | 0.15 |
| Heartbeat, scored on 1st half | 0.75 | 0.56 | 0.19 |
| Heartbeat, all data | 0.77 | 0.56 | 0.17 |
| Fake rhythm, all data | 0.64 | 0.54 | 0.31 |

The motion-only source map (panel F) is a ~10 mm wide band that runs through vessels 1, 3, 4 and 5. It agrees with
where the major vessels are, but it is far too broad to resolve them, and random vessel-shaped placements often do
as well.

A greedy fit allowing only 3–6 point sources was not reproducible between halves (not in the figure).

## What this means

- The heartbeat motion carries some information about where the major vessels are, at a scale of several millimetres.
  The forward test beats shifted maps, the fake rhythm is flat, and kernel choices agree between the two halves.
- It is not strong enough to verify motion-based mapping. The stricter scrambled control is p = 0.065, and the inverse
  is not significant.
- The limiting factors are the same as before:
  - **Overlapping pushes:** with a drag kernel of ~8 mm, the six vessels' pushes overlap heavily.
  - **Missing sources:** vessels outside the 2D slice push the tissue but are missing from the source map.
  - **Mixed answer key:** veins, which barely pulse, are mixed in with arteries.
  - **Only axial motion** is measured.

## Next steps that would make this test decisive

1. **Arteries-only source map** (from ULM flow direction and pulsatility). Veins currently dilute the source map.
2. **3D:** beamform the volume so that out-of-slice vessels enter the source map, and fit the same forward model in 3D.
3. **More beats or an ECG:** noise in the map falls with the square root of the number of beats.
