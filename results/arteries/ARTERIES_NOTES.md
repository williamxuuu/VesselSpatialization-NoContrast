# Arteries from bubble flow, and the vessel tests with an arteries-only answer key (Nov 17, 2026)

**Short answer:** labelling arteries worked very well, but it did not make motion-based vessel mapping decisive.

- **Pulsatile flow is strong, reproducible and specific.** The bubble (blood) velocity swings with the ECG-free
  heartbeat in 27% of pixels (p < 0.001), against 0.2% for the fake 0.6 s rhythm. The pixel map is nearly identical
  in the two halves of the recording (r = 0.84; fake rhythm r = 0.07).
  - Vessels 2 and 3 pulse at 1.4 mm/s with p ≈ $10^{-10}$ to $10^{-12}$, and with the same amplitude in both halves.
  - Vessel 4 shows no flow pulsation.
  - A large region on the right of the slice (lateral 8–18 mm, depth 12–35 mm) pulses strongly but is not one of
    the six bright "major vessels".
- **Tissue pulses more where blood pulses** (p = 0.011 and p = 0.037, depending on which half supplies the artery map).
- **The forward model with arteries as sources is still borderline** (p = 0.055). The motion-only source scan is
  not significant.

Figure: `arteries.png`. Numbers: `arteries_summary.json`. Code: `scripts/extract_blood.py` (run on the full dataset,
216 recordings) and `scripts/analyze_arteries.py`.

## Method

1. **Blood signal locked to the heartbeat.** For every recording, the SVD blood part of the signal is locked to the
   ECG-free heartbeat phase (Plan A). Per pixel this gives the mean and the heartbeat-locked fundamental of:
   - blood power at SVD cutoff 24 (`p24`);
   - blood power at a stricter cutoff of 48 (`p48`);
   - blood power restricted to Doppler shifts above 15 Hz (`pfast`), where tissue cannot leak in;
   - axial blood velocity from the lag-1 phase (`vel`).

   The same is done for the fake 0.6 s rhythm. A related clinical measure, the pulsatility index, is
   $\text{PI} = (v_{\max}-v_{\min})/v_{\text{mean}}$; here we measure the size of the heartbeat swing directly.
2. **Significance.** A real heartbeat effect has the same phase in every recording, while noise has random phases.
   The Rayleigh statistic
   $$R = \frac{\left|\sum_r c_r\right|^2}{\sum_r |c_r|^2}$$
   over recordings $r$ (with $c_r$ that recording's heartbeat-locked coefficient) gives $p \approx e^{-R}$ under the
   null of random phases.
3. **Why it can't be tissue leaking into the blood signal.** Tissue moves with the pulse at about
   $2\pi f A = 2\pi \times 1.25\ \text{Hz} \times 10.8\ \mu\text{m} \approx 0.09\ \text{mm/s}$. A leak can't produce
   swings of 1–1.5 mm/s, and the fake rhythm shows nothing.
4. **Artery map.** Pixels whose blood velocity pulses at $p < 10^{-4}$, weighted by pulsation amplitude (smoothed
   0.5 mm). It is built from one half of the recordings and always tested against tissue motion from the **other**
   half, so the two never share noise. The maps from the two halves cover 10% and 14% of the slice and agree
   with r = 0.78.
5. **Tests**, each against the same procedure on artery maps shifted 3–12 mm (wrapping around):
   - **Tissue pulse power.** The heartbeat-locked tissue motion (smooth trend removed), multiplied across the two
     halves. This product is not inflated by noise. The test compares the artery region with pixels more than
     2 mm from it.
   - **The forward model** from `vsnc/forward.py`, with the artery map as the source.
   - **The motion-only source scan** (4 mm drag kernel). Both signs are reported because the sign was not fixed in
     advance.

## Results (209 recordings after motion QC)

**Per vessel**, axial blood-velocity pulsation (heartbeat-locked fundamental):

| # | Depth, lateral (mm) | Mean flow (mm/s) | Pulsation (mm/s) | p | 1st / 2nd half (mm/s) | Fake rhythm (mm/s) | Read |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 20.8, −4.1 | +3.3 | 0.43 | $6\times10^{-3}$ | 0.45 / 0.42 | 0.17 | weakly pulsatile |
| 2 | 22.6, +17.1 | −5.3 | 1.40 | $3\times10^{-10}$ | 1.38 / 1.41 | 0.15 | **pulsatile (artery-like)** |
| 3 | 27.5, +0.9 | +2.9 | 1.42 | $6\times10^{-12}$ | 1.42 / 1.42 | 0.52 | **pulsatile (artery-like)** |
| 4 | 29.9, −2.3 | −0.1 | 0.26 | 0.25 | 0.36 / 0.16 | 0.11 | steady or no axial flow |
| 5 | 30.9, +5.9 | +1.6 | 0.57 | $1\times10^{-3}$ | 0.20 / 0.94 | 0.19 | inconsistent between halves |
| 6 | 38.0, +8.6 | 0.0 | 0.41 | 0.03 | 0.35 / 0.54 | 0.08 | flow mostly sideways; its power pulses (`pfast` 27%, p = 0.004) |

- **Flow direction.** Vessels 2 and 3 flow in opposite directions along the beam (−5.3 vs +2.9 mm/s), yet both pulse.
- **Velocity vs power.** Velocity pulsation is a much clearer label than power pulsation. Only vessel 6 has
  significant power pulsation in the leak-proof `pfast` measure.
- **Caveat: only the axial part is seen.** Velocity is only the along-the-beam component in one 2D slice, so a vessel
  running sideways (4, 6) shows little velocity pulsation even if it is an artery.

**Tests against the artery map**:

| Test | Heartbeat | Shifted artery maps | p | Fake rhythm |
| --- | --- | --- | --- | --- |
| Tissue pulse power, artery region − far (map from 1st half) | +0.44 µm² | +0.05 | **0.011** | +0.002 |
| Same, map from 2nd half | +0.36 µm² | +0.06 | **0.037** | +0.002 |
| Forward model, held-out $R^2$ gain | +0.029 | +0.011 | 0.055 | −0.044 (p = 0.71) |
| Forward model, near field only (≤ 2 mm) | +0.017 | +0.005 | 0.18 | — |
| Motion-only source scan, AUC (best sign) | 0.73 / 0.68 | 0.57 / 0.56 | 0.10 / 0.18 | 0.67 / 0.62 |

In the forward model the two halves chose different kernels. The motion-only scan also scores fairly high on the
fake rhythm, so its AUC reflects broad spatial structure more than arteries.

## What this means

- **Contrast-free in principle:** the heartbeat can be tracked from tissue alone (Plan A), and with bubbles that
  tracking labels arterial flow cleanly, with no ECG.
- **Real but weak link:** tissue does pulse more where blood pulses, in both cross-half directions, while the fake
  rhythm is flat.
- **Not enough to map vessels from motion in 2D.** The forward model and the inverse are not significant against
  shifted maps.
- **Edge caveat:** the strongest pulsatile region sits near the right edge of the aperture. The shifted-map null
  controls location only partly, so an edge effect in motion estimation can't be fully excluded.

## Next steps

- **3D:** beamform the volume (8 element rows), redo the pulsatile-flow map and the tissue tests in 3D, so
  out-of-slice arteries are included. This is the main remaining limit.
- **Cross-check with Aleph:** ask whether their ULM labels arteries and veins, and compare it with this map.
- **Timing:** relate the timing of blood-velocity pulsation (pulse arrival) to the timing of tissue motion vessel by
  vessel. That would be a sharper, per-artery test than amplitude.
