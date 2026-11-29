# Forward model of vessel pulsation

Each vessel is modelled as a pulsating source whose push spreads into the surrounding tissue. The question is whether
the vessels predict the heartbeat-locked tissue motion on held-out recordings, beyond a smooth spatial trend.

With the complete vessel map (vessels detected by consistent blood flow or bubble brightness), they do not. The
held-out prediction is no better than vessel maps moved to wrong places, and the motion-only source scan is at chance.
An earlier version that used only the six brightest vessels scored a marginal $p = 0.02$; that result does not hold
once the vessel map is complete. In a single 2D plane, the vessel-specific part of the tissue motion is not
recoverable with this model. The tissue-pulse test in [arterial_flow](../arterial_flow/) and the vessel-ring test in
[cardiac_gating](../cardiac_gating/) remain the positive tissue–vessel results.

![Forward model](forward_model.png)

Code: `vsnc/forward.py`, `scripts/analyze_forward_model.py`. Numbers: `summary.json` (complete vessel map) and
`summary_bright_vessels_only.json` (six brightest vessels; `--vessels bright`).

## Method

1. **Vessels.** Two detectors are combined:
   - **flow:** mean axial blood velocity at least 2 mm/s, in the same direction, in both halves of the session;
   - **brightness:** blobs at least 2 dB above the 3 mm local background.

   Together they give 10 vessels at least 1 mm² in size (`vsnc.forward.flow_vessels`). Each vessel pixel is a
   source of equal strength.
2. **Kernels.** Each source pushes tissue through two kernels, with scale $L \in \{0.5, 1, 2, 4, 8\}$ mm:
   - a drag kernel $e^{-r/L}$, for tissue moving with the vessel;
   - an expansion kernel $\dfrac{\Delta z}{r^2 + r_0^2}\, e^{-r/L}$ with $r_0 = 0.5$ mm, the axial part of a
     radial swelling.
3. **Held-out fit.** Fitted on the first half of the session and scored on the second, and the reverse. Kernel scales
   are chosen on the training half only. A cubic polynomial in depth and lateral position is always included. The
   score is the held-out $R^2$ gain over the polynomial alone.
4. **Nulls.** The same procedure, kernel choice included, is run on 200 vessel maps shifted 3–12 mm, and on 200 maps
   with each vessel moved independently within the central region. A 0.6 s control rhythm is run through everything.
5. **Per-vessel model.** One free amplitude per vessel (4 mm drag kernel), scored the same held-out way against 300
   shifted vessel sets.
6. **Inverse.** A matched-filter scan over candidate source points every ~1 mm (kernel shape from the other half),
   scored by how well it separates vessel pixels from pixels more than 2 mm from any vessel (AUC), against 1,000
   shifted masks.

## Results (209 recordings)

| | Heartbeat | Near field only ($L \le 2$ mm) | Control rhythm |
| --- | --- | --- | --- |
| Held-out $R^2$ gain over smooth trend | +0.003 | −0.000 | −0.024 |
| Shifted maps: median, $p$ | +0.006, $p = 0.70$ | +0.004, $p = 0.85$ | −0.025, $p = 0.47$ |
| Scrambled vessels: median, $p$ | +0.011, $p = 0.91$ | +0.005, $p = 0.86$ | −0.020, $p = 0.54$ |
| Kernels chosen (both folds) | drag 4 mm, expansion 8 mm | drag 2 mm | inconsistent |

**Per-vessel model:**
- **Agreement between halves.** The fitted amplitudes agree closely ($r = 0.96$; control rhythm $r = -0.38$).
  Tissue around the strongly pulsatile vessels on the right (1, 4, 6, 9) moves opposite to the slice-average pulse;
  tissue around central vessels (2, 5, 10) moves with it.
- **Not vessel-specific.** The held-out gain (+0.035) is no better than shifted vessel sets (median +0.032,
  $p = 0.33$). The agreement reflects broad spatial structure in the motion map, not the vessels themselves.

**Inverse (motion only):**

| | AUC, vessels vs > 2 mm away | Shifted masks median | $p$ |
| --- | --- | --- | --- |
| Scored on 2nd half | 0.52 | 0.49 | 0.42 |
| Scored on 1st half | 0.49 | 0.48 | 0.47 |
| All recordings | 0.50 | 0.49 | 0.47 |
| Control rhythm | 0.44 | 0.46 | 0.56 |

**Six brightest vessels only** (`summary_bright_vessels_only.json`): held-out gain +0.024. That is $p = 0.020$
against shifted maps and $p = 0.065$ against scrambled vessels, with inverse AUC 0.77 ($p = 0.16$). This version left
out the two most strongly pulsatile vessels, and its result is not robust to completing the vessel map.
