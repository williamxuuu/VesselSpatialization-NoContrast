# Local pulse timing

Each location in the slice has a stable pulse arrival time relative to the slice average, varying by up to about
±10 ms, and the timing map repeats across the session. At the scale of this slice the timing pattern is organized
over several millimetres rather than around individual vessels.

![Pulse timing](pulse_timing.png)

Code: `scripts/analyze_pulse_timing.py`. Numbers: `summary.json`.

## Method

Each recording's heartbeat-locked local-motion coefficient is rotated so the slice-wide pulse is real. The
quadrature (imaginary) part $Q$ is the motion a quarter cycle ahead of the pulse. For small delays it equals
$2\pi f \tau A$, so the lead time is

$$\tau \approx \frac{Q}{2\pi f A}$$

where $A = 4.47$ µm is the slice-average pulse amplitude at $f = 1.25$ Hz (1 µm of $Q$ ≈ 28 ms). A positive
$\tau$ means a location pulses earlier than the slice average. Bulk translation and uniform strain are removed first.

## Results (209 recordings; vessel tests on recordings 22–215, patterns broader than 3 mm removed)

| | Fundamental | 2nd harmonic | 0.6 s control |
| --- | --- | --- | --- |
| Map agreement, first vs second half of the session | $r = 0.60$ | $r = 0.33$ | $r = -0.43$ |
| On vessels minus elsewhere | +1.1 ms, $p = 0.32$ | −0.7 ms, $p = 0.16$ | ~0 |
| 1–2 mm ring minus elsewhere | +1.4 ms, $p = 0.05$ | +0.3 ms, $p = 0.27$ | ~0 |
| Above minus below vessels | −1.9 ms, $p = 0.16$ | −0.2 ms, $p = 0.36$ | ~0 |

Timing alone separates vessel and ring pixels from the rest with an AUC of 0.63, or 0.54 once broad patterns are
removed. Pulse-wave delays across a few centimetres of cerebral arteries are a few milliseconds, close to the timing
resolution here.
