# Pulsatile flow from the heartbeat-locked bubble signal

Locking the bubble (blood) Doppler velocity to the ECG-free cardiac phase separates pulsatile, artery-like flow from
steady flow, pixel by pixel. The resulting map is highly significant, reproducible across the session and absent
under a control rhythm. Heartbeat-locked tissue motion is stronger where blood flow pulses.

![Pulsatile flow](arterial_flow.png)

Code: `scripts/extract_blood.py` (run with `scripts/run_blood.sh`), `scripts/analyze_arterial_flow.py`.
Numbers: `summary.json`.

## Method

1. **Blood signal locked to the heartbeat.** In every recording, the SVD blood part of the signal is locked to the
   cardiac phase. Per pixel this gives the mean and the heartbeat-locked fundamental of four quantities:
   - blood power at SVD cutoff 24 (`p24`);
   - blood power at a stricter cutoff of 48 (`p48`);
   - blood power restricted to Doppler shifts above 15 Hz (`pfast`), which tissue motion cannot reach;
   - axial blood velocity from the lag-1 phase (`vel`).

   Each is also computed for the 0.6 s control rhythm.
2. **Significance.** A cardiac effect has a consistent phase across recordings; noise does not. For recording
   coefficients $c_r$, the Rayleigh statistic
   $$R = \frac{\left|\sum_r c_r\right|^2}{\sum_r |c_r|^2}$$
   gives $p \approx e^{-R}$.
3. **Leakage check.** Tissue moves with the pulse at about
   $2\pi f A = 2\pi \times 1.25\ \text{Hz} \times 10.8\ \mu\text{m} \approx 0.09\ \text{mm/s}$, an order of
   magnitude below the observed velocity pulsation.
4. **Pulsatile-flow map.** Pixels whose blood velocity pulses at $p < 10^{-4}$, weighted by pulsation amplitude
   (smoothed 0.5 mm). The map is built from one half of the session and always compared with tissue motion from
   the other half, so the two never share noise.
5. **Tissue tests**, each against 3–12 mm shifts of the pulsatile-flow map:
   - **Tissue pulse power.** The heartbeat-locked tissue motion (smooth trend removed), multiplied across the two
     halves, which removes the bias from noise. The pulsatile region is compared with pixels more than 2 mm away.
   - **The forward model** of [forward_model](../forward_model/), with the pulsatile-flow map as the source.
   - **The motion-only source scan.**

## Results (209 recordings)

**Pixel map:**
- 27% of pixels have $p < 0.001$, against 0.2% under the control rhythm.
- The two halves of the session agree with $r = 0.84$ (control $r = 0.07$).
- The strongest pulsatile flow covers a broad region at lateral 8–18 mm and depth 12–35 mm, together with vessels
  2 and 3.

**Per vessel**, axial blood-velocity pulsation:

| # | Depth, lateral (mm) | Mean axial flow (mm/s) | Pulsation (mm/s) | $p$ | 1st / 2nd half (mm/s) | Control (mm/s) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 20.8, −4.1 | +3.3 | 0.43 | $6\times10^{-3}$ | 0.45 / 0.42 | 0.17 |
| 2 | 22.6, +17.1 | −5.3 | **1.40** | $3\times10^{-10}$ | 1.38 / 1.41 | 0.15 |
| 3 | 27.5, +0.9 | +2.9 | **1.42** | $6\times10^{-12}$ | 1.42 / 1.42 | 0.52 |
| 4 | 29.9, −2.3 | −0.1 | 0.26 | 0.25 | 0.36 / 0.16 | 0.11 |
| 5 | 30.9, +5.9 | +1.6 | 0.57 | $1\times10^{-3}$ | 0.20 / 0.94 | 0.19 |
| 6 | 38.0, +8.6 | 0.0 | 0.41 | 0.03 | 0.35 / 0.54 | 0.08 |

- **Opposite flow, same pulse.** Vessels 2 and 3 carry flow in opposite axial directions and both pulse strongly.
- **Power vs velocity.** Vessel 6 has little axial flow, but its leakage-free power (`pfast`) pulses by 27%
  ($p = 0.004$).
- **Velocity is the clearer label.** Power pulsation is weaker overall than velocity pulsation.

**Tissue motion against the pulsatile-flow map:**

| Test | Cardiac phase | Shifted maps | $p$ | Control |
| --- | --- | --- | --- | --- |
| Tissue pulse power, pulsatile region minus far (map from 1st half) | +0.44 µm² | +0.05 | **0.011** | +0.002 |
| Same, map from 2nd half | +0.36 µm² | +0.06 | **0.037** | +0.002 |
| Forward model, held-out $R^2$ gain | +0.029 | +0.011 | 0.055 | −0.044 |
| Forward model, near field only (≤ 2 mm) | +0.017 | +0.005 | 0.18 | — |
| Motion-only source scan, AUC | 0.73 / 0.68 | 0.57 / 0.56 | 0.10 / 0.18 | 0.67 / 0.62 |

Only the axial component of blood velocity in one elevation plane is measured, so vessels running across the beam
show little velocity pulsation regardless of type.
