# ECG-free cardiac gating

The heartbeat is recovered from the tissue signal itself and tracked through all 216 recordings, giving every frame
a cardiac phase. Local tissue motion, with bulk translation and uniform strain removed, is strongly locked to that
phase and not to a control rhythm. A 1–2 mm ring around vessels moves more in step with the heartbeat than tissue
elsewhere, on held-out recordings.

![Cardiac gating](cardiac_gating.png)

Code: `vsnc/beat_phase.py`, `scripts/cardiac_phase.py`, `scripts/beat_locked_maps.py`,
`scripts/analyze_cardiac_gating.py`. Numbers: `summary.json`.

## Method

1. **Beats.** Sharp drops in the whole-slice displacement (the fast systolic phase) are detected in each recording
   from channel-domain motion in the deeper depth bands.
2. **One clock.** Recordings are placed back to back with a 75 ms dead time. Matching beat intervals across
   recording boundaries to those inside recordings puts the dead time at 50–100 ms; a ±25 ms change shifts cardiac
   phase by about 3%.
3. **Clean-up.** Beats closer than 0.55 of a period are merged and missed beats are filled in. Of 307 beats, 72 were
   filled in, and 99.6% of frames receive a phase.
4. **Phase.** $\varphi = (t - t_k)/(t_{k+1} - t_k)$ between consecutive beats $t_k$, $t_{k+1}$.
5. **Gating.** In each recording, local motion is projected onto $e^{-i2\pi\varphi}$ and the recordings are
   averaged. The control repeats this with a fixed 0.6 s rhythm on the same clock.

Recordings whose slice-mean motion exceeds the median + 5 MAD are excluded (7 of 216), leaving 209.

## Results

| | Cardiac phase | 0.6 s control |
| --- | --- | --- |
| Heart rate | 75 bpm | — |
| Median beat interval, inside recordings / across boundaries | 0.82 s / 0.80 s | — |
| Phase locking of the whole-slice pulse (0–1) | 0.87 | 0.03 |
| Median repeatability of the local-motion map (standard errors) | 6.6 | 0.5 |
| Map agreement, first vs second half of the session | $r = 0.66$ | $r = -0.32$ |
| 1–2 mm ring minus elsewhere, recordings 22–215 | **+0.29 µm, $p = 0.013$** | +0.006 µm, $p = 0.10$ |
| On vessels minus elsewhere | +0.04 µm, $p \approx 0.5$ | ~0 |
| Above minus below vessels | −0.19 µm, $p \approx 0.2$ | ~0 |

Vessel tests use the local-motion map with patterns broader than 3 mm removed, against 300 random placements of the
same masks. The heartbeat-locked map closely matches the per-recording map in [motion_maps](../motion_maps/)
($r = 0.99$), which shows that map is cardiac.

Beats are detected in the whole-slice signal, so phase locking of the whole-slice pulse is partly expected by
construction. The independent evidence is the local motion, which is not used for beat detection.
