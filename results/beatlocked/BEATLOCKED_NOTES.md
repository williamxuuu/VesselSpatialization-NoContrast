# Plan A: heartbeat tracked from the data itself (Nov 16, 2026)

**Short answer:** a heartbeat can be tracked through all 4 minutes without an ECG, and the local tissue
motion pattern found earlier is locked to it, not to arbitrary ~1 s motion. The 1–2 mm ring around vessels
moves more in step with the heartbeat than tissue elsewhere (+0.29 µm, p = 0.013 in recordings 22–215).
Vessels still cannot be located from this motion on their own.

Figure: `beatlocked.png`. Numbers: `beatlocked_summary.json`.

## Method (`vsnc/beat_phase.py`, `scripts/beat_locked.py`, `scripts/analyze_beatlocked.py`)

1. **Beats:** sharp drops in the whole-slice displacement (the fast systolic phase), detected per recording.
2. **One clock:** recordings placed back to back with a 75 ms dead time. Matching beat intervals across joins
   to those inside recordings puts the gap at ~50–100 ms; ±25 ms shifts heartbeat phase by only ~3%.
3. **Clean-up:** beats closer than 0.55 of a period merged; missed beats filled in (72 of 307, 23%).
4. **Phase** 0–1 between consecutive beats for every frame (99.6% of frames covered).
5. **Gating:** per recording, local motion (after removing bulk translation + uniform strain) projected onto
   the heartbeat phase; recordings averaged. **Control:** the same with a fake 0.6 s rhythm.

## Results (209 recordings; same 7 high-motion recordings excluded)

| | Tracked heartbeat | Fake 0.6 s rhythm |
| --- | --- | --- |
| Heart rate | 75 bpm (intervals 0.82 s inside recordings, 0.80 s across joins) | – |
| Whole-slice pulse locked to the rhythm (0–1) | 0.87 | 0.03 |
| Local-motion map repeatability, median (chance ≈ 1.1) | 6.6 | 0.5 |
| First vs. second half of the 4 min | r = 0.66 | r = −0.32 |
| Ring − elsewhere, recordings 22–215 (broad pattern removed) | +0.29 µm, p = 0.013 | +0.006 µm, p = 0.10 |
| On vessels − elsewhere | +0.04 µm, p ≈ 0.5 | ~0 |
| Above − below vessels | −0.19 µm, p ≈ 0.2 | ~0 |

The heartbeat-locked map is nearly identical to the earlier "relative to each recording's own pulse" map
(r = 0.99), so that pattern was cardiac.

## Caveats

- The beats are found in the whole-slice signal, so the whole-slice pulse being locked is partly built in.
  The independent test is the *local* motion (bulk and uniform strain removed), which was not used to
  find beats.
- Cardiac-locked does not yet mean vessel-specific: the ring effect is small, and motion alone does not
  locate vessels well (AUC ≈ 0.57 after removing the broad pattern).
- One subject, one 2D slice, unvalidated CPU beamformer, SVD power-Doppler "vessels", tests not corrected
  for multiple comparisons.

## Next

- **Plan B:** blood-derived pulse (bubble power in large vessels, frame by frame) as a reference independent
  of tissue motion; requires one more extraction pass.
- Pulse *timing* maps: arrival delay of the local pulse relative to the global one, which should be more
  vessel-specific than amplitude.
- 3D volume on a GPU.
