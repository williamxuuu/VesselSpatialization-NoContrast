# Full dataset: all 216 recordings (Nov 16, 2026)

**Short answer:** the tissue signal that ULM discards carries a strongly repeatable motion pattern that is
locked to the slice-wide pulse. Tissue in a 1–2 mm ring around the vessels moves more in step with it than
tissue elsewhere, and that held up in data not used to find it. But the per-recording method cannot tell
heartbeat motion apart from other ~1 s motion, so "cardiac pulsation around vessels" is a hypothesis,
not a result. The earlier above/below-vessel hint did not replicate.

Figure: `full_fc1.10.png`. Numbers: `full_fc1.10_summary.json`, `fc_sensitivity.json`.

## What was run

- All 216 recordings extracted on a laptop CPU overnight (full features, ~80 s per recording).
- Each recording reduced to relative local-motion maps (`scripts/stage_per_recording.py`), then
  analyzed with `scripts/analyze_full.py`.
- Choices fixed before looking at full-data maps: heart rate from within-recording fits;
  exclude recordings whose slice-mean motion exceeds median + 5 MAD (7 excluded: 25, 33, 36, 37, 107,
  171, 206 → 209 used); the same three vessel tests and random-location null as for recordings 0–21;
  **replication = recordings 22–215 only**.

## Results

| Measure | Value |
| --- | --- |
| Heart rate (peak of mean within-recording fit) | 1.10 Hz = 66 bpm; broad peak, 0.9–1.2 Hz nearly equal |
| Repeatability of the local-motion map (median, std. errors) | 7.6 (random-rotation null 95%: 1.2) |
| Split-half agreement, first vs. second half of the 4 min | r = 0.69 |
| Split-half agreement, even vs. odd recordings | r = 0.99 (neighbours in time, so not independent) |

Vessel tests, broad pattern (> 3 mm) removed, against 300 random placements of the same masks:

| Test | Recordings 0–21 (first look) | Recordings 22–215 (replication) |
| --- | --- | --- |
| On vessels − elsewhere | +0.13 µm, p = 0.25 | −0.00 µm, p = 0.43 |
| **1–2 mm ring − elsewhere** | +0.19 µm, p = 0.04 | **+0.26 µm, p = 0.013** |
| Above − below vessels | −0.39 µm, p = 0.013 | −0.17 µm, p = 0.22 |

## The catch: this is not yet heartbeat-specific

The ring effect and the repeatability are essentially the same at 1.05, 1.10, 1.15, 1.25 *and* 1.40 Hz
(ring − elsewhere 0.21–0.26 µm, p = 0.015 at every one; `fc_sensitivity.json`). A window one beat long
(≈ 0.9 s) cannot separate frequencies closer than about 1 Hz apart, so the method measures "local motion
that moves with the whole slice on ~1 s timescales". The heartbeat is the most likely source, but probe
or head motion on the same timescale would look the same.

## Honest caveats

- One subject, one session, one 2D slice; the six vessel tests are not corrected for multiple comparisons
  (p = 0.013 would not survive a strict Bonferroni cut of 0.05/6).
- Recordings 22–215 are independent in time from 0–21 but come from the same brain, the same probe position
  and the same vessel mask.
- The "vessels" are SVD power-Doppler blobs, not ULM tracks; the beamformer is an unvalidated CPU port.
- The map drifts over 4 minutes (first/second-half r = 0.69).

## What would make it heartbeat-specific

1. Longer continuous windows: the true dead time between recordings (Aleph's raw timestamps) would allow
   multi-beat lock-in with real frequency resolution.
2. A cardiac reference: if the original acquisition logged ECG or pulse oximetry, gate on it directly.
3. A frequency-resolved control: compare against heart-rate harmonics vs. clearly non-cardiac bands once
   windows are long enough.
