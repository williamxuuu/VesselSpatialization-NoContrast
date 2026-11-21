# Forward model of vessel pulsation

Each major vessel is modelled as a pulsating source whose push spreads into the surrounding tissue. The model asks
whether the vessels in the bubble map predict the heartbeat-locked tissue motion on held-out recordings, beyond a
smooth spatial trend. It does, modestly. The prediction beats shifted vessel maps ($p = 0.02$), sits at the edge of
significance against vessels scrambled within the central region ($p = 0.065$), and vanishes under a control
rhythm. The inverse, locating vessels from motion alone, gives a broad band through the central vessels that is not
significant against random placements.

![Forward model](forward_model.png)

Code: `vsnc/forward.py`, `scripts/analyze_forward_model.py`. Numbers: `summary.json`.

## Method

1. **Sources.** Bubble power is smoothed at 0.5 mm, and a 3 mm local background (computed inside the imaged region
   only) is subtracted. Blobs at least 2 dB above background and at least 1 mm² give 6 major vessels. Source
   strength is the excess in dB.
2. **Kernels.** Each source pushes tissue through two kernels, with scale $L \in \{0.5, 1, 2, 4, 8\}$ mm:
   - a drag kernel $e^{-r/L}$, for tissue moving with the vessel;
   - an expansion kernel $\dfrac{\Delta z}{r^2 + r_0^2}\, e^{-r/L}$ with $r_0 = 0.5$ mm, the axial part of a
     radial swelling.
3. **Held-out fit.** Fitted on the first half of the session and scored on the second, and the reverse. Kernel
   scales are chosen on the training half only. A cubic polynomial in depth and lateral position is always included,
   so a generic smooth pattern cannot be attributed to vessels. The score is the held-out $R^2$ gain over the
   polynomial alone.
4. **Nulls.** The same procedure, kernel choice included, is run on 200 vessel maps shifted 3–12 mm, and on 200 maps
   with each vessel moved independently within the central region. The 0.6 s control rhythm is run through
   everything.
5. **Inverse.** A matched-filter scan over candidate source points every ~1 mm, with the kernel shape taken from the
   other half. It is scored by how well it separates major-vessel pixels from pixels more than 2 mm away (AUC),
   against 1,000 shifted masks.

## Results (209 recordings)

| | Cardiac phase | Near field only ($L \le 2$ mm) | 0.6 s control |
| --- | --- | --- | --- |
| Held-out $R^2$ gain over smooth trend | +0.024 | +0.011 | −0.013 |
| Shifted maps: median, $p$ | +0.013, **$p = 0.020$** | +0.005, $p = 0.21$ | −0.021, $p = 0.38$ |
| Scrambled vessels: median, $p$ | +0.009, $p = 0.065$ | +0.004, $p = 0.19$ | −0.019, $p = 0.35$ |
| Kernels chosen (both folds) | drag 8 mm, expansion 4 mm | — | inconsistent |

**Per-vessel pulse amplitude** (drag kernel, µm at the vessel; first half / second half):

| # | Depth, lateral (mm) | 1st half | 2nd half |
| --- | --- | --- | --- |
| 1 | 20.8, −4.0 | +1.67 | +1.80 |
| 2 | 22.6, +17.0 | +0.56 | −1.40 |
| 3 | 27.4, +1.0 | +1.36 | +0.36 |
| 4 | 30.0, −2.3 | −0.21 | +0.70 |
| 5 | 31.0, +6.0 | +0.11 | +0.92 |
| 6 | 38.0, +8.5 | +1.12 | +2.29 |

**Inverse (motion only):**

| | AUC, major vessels vs > 2 mm away | Shifted masks median | $p$ |
| --- | --- | --- | --- |
| Scored on 2nd half | 0.77 | 0.57 | 0.15 |
| Scored on 1st half | 0.75 | 0.56 | 0.19 |
| All recordings | 0.77 | 0.56 | 0.16 |
| 0.6 s control | 0.64 | 0.54 | 0.31 |

The selected 8 mm drag kernel means neighbouring vessels' contributions overlap strongly in a single plane. The
same model is re-run with the pulsatile-flow map as the source in [arterial_flow](../arterial_flow/).
