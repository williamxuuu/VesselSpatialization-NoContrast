# Pulsatile flow from the heartbeat-locked bubble signal

Locking the bubble (blood) Doppler velocity to the ECG-free cardiac phase separates pulsatile, artery-like flow from
steady flow, pixel by pixel, and identifies five pulsatile vessels. The resulting map is highly significant,
reproducible across the session and absent under a control rhythm. Heartbeat-locked tissue motion is stronger where blood flow pulses.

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
   - **The forward model** of [forward_model](../forward_model/), with the pulsatile-flow map (weighted by pulsation)
     as the source.
   - **The motion-only source scan.**

## Results (209 recordings)

**Pixel map:**
- 27% of pixels have $p < 0.001$, against 0.2% under the control rhythm.
- The two halves of the session agree with $r = 0.84$ (control $r = 0.07$).
- The strongest pulsatile flow lies at lateral 8–18 mm and depth 12–35 mm (vessels 1, 4, 6 and 9), with vessel 5
  near the centre.

**Vessels.** Vessels are detected two ways and combined: consistent blood flow (same direction and at least
2 mm/s along the beam in both halves of the session) and bubble brightness (blobs at least 2 dB above the 3 mm local
background). Flow finds vessels that are not compact bright blobs, including the two most strongly pulsatile
vessels in the slice (1 and 6); brightness finds vessels whose flow runs across the beam and so shows little axial velocity (7, 10).

**Per vessel**, axial blood-velocity pulsation:

| # | Depth, lateral (mm) | Detected by | Mean axial flow (mm/s) | Pulsation (mm/s) | $p$ | 1st / 2nd half (mm/s) | Control (mm/s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 17.2, +16.7 | flow | +3.6 | **2.07** | $2\times10^{-32}$ | 1.61 / 2.52 | 0.11 |
| 2 | 20.5, −4.2 | flow + brightness | +3.2 | 0.40 | $3\times10^{-3}$ | 0.37 / 0.44 | 0.17 |
| 3 | 22.2, −8.4 | flow | +2.6 | 0.27 | 0.05 | 0.17 / 0.40 | 0.02 |
| 4 | 22.3, +16.7 | flow + brightness | −4.9 | **1.34** | $4\times10^{-11}$ | 1.34 / 1.38 | 0.12 |
| 5 | 27.4, +0.9 | flow + brightness | +2.9 | **1.35** | $1\times10^{-11}$ | 1.34 / 1.35 | 0.52 |
| 6 | 27.8, +14.0 | flow | +2.8 | **1.68** | $1\times10^{-28}$ | 1.42 / 1.95 | 0.08 |
| 7 | 29.9, −2.3 | brightness | −0.1 | 0.26 | 0.2 | 0.36 / 0.16 | 0.11 |
| 8 | 30.3, +6.4 | flow + brightness | +2.1 | 0.58 | $1\times10^{-4}$ | 0.29 / 0.87 | 0.08 |
| 9 | 35.5, +16.4 | flow | +2.3 | **0.88** | $5\times10^{-11}$ | 0.71 / 1.06 | 0.22 |
| 10 | 38.0, +8.6 | brightness | 0.0 | 0.41 | 0.03 | 0.35 / 0.54 | 0.08 |

Bold: pulsatile ($p < 10^{-4}$ overall and $p < 0.01$ in each half). Five of ten vessels are pulsatile. Vessels 4 and
5 carry flow in opposite axial directions and both pulse. Vessel 7 has no net axial flow despite strong bubble
signal, consistent with flow running across the beam; its pulsation cannot be assessed from axial velocity.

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
