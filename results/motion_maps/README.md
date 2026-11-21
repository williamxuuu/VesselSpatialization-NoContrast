# Per-recording heartbeat-rate motion maps

Each 1.08 s recording is analysed on its own, relative to its own slice-wide pulse, so the analysis makes no
assumption about the dead time between recordings. The discarded tissue signal carries a strongly repeatable local
motion pattern locked to the slice-wide pulse. A 1–2 mm ring around vessels moves more in step with it than tissue
elsewhere, and this replicates on recordings not used to design the tests.

![Motion maps](motion_maps.png)

Code: `vsnc/per_recording.py`, `scripts/per_recording_maps.py`, `scripts/analyze_motion_maps.py`.
Numbers: `summary.json`, `heart_rate_sensitivity.json`.

## Method

- **Heart rate.** For each candidate rate, a trend plus fundamental plus second-harmonic model is fitted to the
  slice-mean motion inside every recording. The rate with the highest mean $R^2$ is used.
- **Local maps.** Each recording is analysed in a sliding window exactly one heart period long, so every phase of the
  cycle is covered even when a recording starts mid-beat. Each pixel's motion is expressed relative to that
  recording's slice-wide pulse, after bulk translation and uniform strain are removed.
- **Exclusion.** Recordings whose slice-mean motion exceeds the median + 5 MAD are excluded (25, 33, 36, 37, 107,
  171, 206), leaving 209.
- **Vessels.** The top 3% of bubble power define the vessels.
- **Tests.** Three vessel tests (on vessels, a 1–2 mm ring, and above minus below), compared with 300 random
  placements of the same masks. Recordings 22–215 form the replication set.

## Results

| Measure | Value |
| --- | --- |
| Heart rate (peak of within-recording fit) | 1.10 Hz (66 bpm); the peak is broad, 0.9–1.2 Hz |
| Median repeatability of the local-motion map | 7.6 standard errors (random-rotation null, 95%: 1.2) |
| Map agreement, first vs second half of the session | $r = 0.69$ |

Vessel tests, with patterns broader than 3 mm removed:

| Test | Recordings 0–21 | Recordings 22–215 (replication) |
| --- | --- | --- |
| On vessels minus elsewhere | +0.13 µm, $p = 0.25$ | −0.00 µm, $p = 0.43$ |
| **1–2 mm ring minus elsewhere** | +0.19 µm, $p = 0.04$ | **+0.26 µm, $p = 0.013$** |
| Above minus below vessels | −0.39 µm, $p = 0.013$ | −0.17 µm, $p = 0.22$ |

A window one beat long resolves frequency only to about 1 Hz, so the results are essentially the same at every
candidate rate from 1.05 to 1.40 Hz (`heart_rate_sensitivity.json`). This analysis alone therefore identifies motion
locked to the slice-wide pulse at the ~1 s scale. [cardiac_gating](../cardiac_gating/) establishes that the pattern
is cardiac: the heartbeat-locked map matches this one with $r = 0.99$ and vanishes under a control rhythm.
