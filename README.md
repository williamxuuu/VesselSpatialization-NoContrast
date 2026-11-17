# VesselSpatialization-NoContrast

**Goal:** find brain vessels *without* contrast agent, using the part of the ultrasound signal that
ultrasound localization microscopy (ULM) throws away.

ULM pipelines remove slow-moving tissue with a temporal SVD ("clutter filtering") and keep only fast
microbubble echoes. But brain tissue pulses with every heartbeat, and tissue near arteries should pulse
differently from tissue far from them. This project asks whether heartbeat-locked motion in the
discarded tissue signal can map vessels, using the contrast ULM map from the *same recording* as free
ground truth.

Data: [Aleph Neuro's open `braindump` sample](https://github.com/alephneuro/braindump): one transcranial
3D acquisition of a human brain, 216 recordings × 240 frames at 222.4 Hz (≈ 4 min), 2 MHz, depth 1–4 cm,
with microbubbles infused.

> Status: **preliminary / work in progress.** Pipelines here are first versions and will change.

## Method (current version)

1. **Stream, don't store.** Each recording (~475 MB compressed) is read from Aleph's public HDF5 with HTTP
   range requests, reduced to features, and discarded (`scripts/extract.py`).
2. **Beamform one slice on CPU.** A sparse-matrix delay-and-sum port of their GPU beamformer produces the
   central elevation slice (`vsnc/beamform.py`; 154 × 161 px, 0.2 × 0.25 mm).
3. **Split tissue from blood.** Per recording, the top 24 of 240 singular components are "tissue"; the rest
   is the blood/bubble signal ULM uses (`vsnc/features.py`).
4. **Measure tissue motion.** Axial displacement from the phase of the lag-1 autocorrelation (Kasai):

$$d_{t} - d_{t-1} = \frac{c}{4\pi f_0}\,\arg\!\Big(\sum_{\text{kernel}} s^{*}_{t-1}\, s_{t}\Big)$$

   with $c = 1600$ m/s and $f_0 = 2$ MHz (≈ 64 µm per radian).
5. **(Superseded) Join recordings on one clock.** Recordings are separated by short dead times. Each gap is estimated by
   matching the decorrelation across the join to the decorrelation-vs-lag curve inside the recordings,
   then bridged by linear interpolation (`vsnc/stitch.py`).
6. **Per-recording, gap-free analysis (current main method, `vsnc/per_recording.py`).** Recordings are
   separated by dead times we cannot measure reliably, so each 1.08 s recording is analyzed on its own:
   it is longer than one heartbeat, so a sliding window exactly one heart period long always covers every
   phase of the cycle, even when the recording starts mid-beat. Each pixel is measured *relative to that
   recording's own global pulse*, and the 22+ recordings are averaged as independent repeats. The heart
   rate is chosen from within-recording fits of the global motion, not from the maps.
7. **Heartbeat-locked maps.** After removing bulk motion and uniform strain (a best-fit plane per time
   point), per-pixel amplitude at the heart rate and its 2nd harmonic:

$$A(\mathbf{r})\,e^{i\varphi(\mathbf{r})} = \frac{2}{N}\sum_{t} d(\mathbf{r},t)\, e^{-i 2\pi f_c t}$$

   compared against the same estimator *between* harmonics (control) and against the bubble power map.

## Run

### Overnight on your own machine (all 216 recordings, CPU only)

```bash
git clone https://github.com/williamxuuu/VesselSpatialization-NoContrast.git
cd VesselSpatialization-NoContrast
bash scripts/run_full.sh            # creates .venv, installs deps, keeps the Mac awake, logs to work/extract_full.log
```

Needs Python 3.9+. Expect roughly 1–1.5 min per recording (mostly the ~475 MB download), ~12 GB of
features in `work/features/`, and ~5.5 GB peak RAM. It is resumable: rerun the same command after any
interruption and finished recordings are skipped. Then:

```bash
source .venv/bin/activate
python -I scripts/analyze_per_recording.py configs/full_local.toml --start 0 --stop 216
```

### Small runs (as used for the preliminary results)

```bash
pip install -r requirements.txt
python -I scripts/extract.py configs/prelim.toml --start 0 --stop 25    # ~1–2 min per recording on 2 CPU cores
python -I scripts/analyze_prelim.py configs/prelim.toml --start 0 --stop 22 --gap-mode capped   # stitched version (superseded)
python -I scripts/analyze_per_recording.py configs/prelim.toml --start 0 --stop 22 --sweep     # per-recording version
```

Feature files (~50 MB per recording) go to `output.features_dir` in the config, outside the repo.

## Known limitations (current version)

- One 2D slice, not the 3D volume; the bubble map is SVD power Doppler, not the official ULM track map.
- The CPU beamformer is not yet validated pixel-for-pixel against Aleph's `mach` GPU output.
- One subject, one session: any map comparison is a proof of concept, not a validated method.
- Tissue/blood split uses a fixed SVD cutoff; some bubble signal can leak into the "tissue" part.

## Results log

| Date | Run | Headline |
| --- | --- | --- |
| 2026-11-17 | [Arteries from bubble flow](results/arteries/ARTERIES_NOTES.md) | Blood-velocity pulsation locked to the ECG-free heartbeat labels arterial flow cleanly (27% of pixels p < 0.001 vs 0.2% fake rhythm; halves r = 0.84; vessels 2–3 at 1.4 mm/s, p ≈ 1e-10). Tissue pulses more where blood pulses (p = 0.011 / 0.037); forward model vs arteries still borderline (p = 0.055); inverse n.s. |
| 2026-11-16 | [Forward model: vessels → motion](results/forward/FORWARD_NOTES.md) | Major-vessel map predicts a little held-out heartbeat motion (beats shifted maps p = 0.02; scrambled p = 0.065; fake rhythm flat); motion-only source map ranks major vessels high (AUC 0.77) but not significantly (p ≈ 0.17). Major-vessel mapping not yet verified in 2D |
| 2026-11-16 | [Pulse-timing maps](results/timing/TIMING_NOTES.md) | Stable per-spot pulse timing (±~10 ms, half-vs-half r = 0.60), but it does not single out vessels (AUC 0.54 after removing broad patterns) |
| 2026-11-16 | [Heartbeat tracked without ECG (plan A)](results/beatlocked/BEATLOCKED_NOTES.md) | 75 bpm tracked through all joins; local motion map is heartbeat-locked (fake-rhythm control flat); ring around vessels +0.29 µm (p = 0.013, replication set) |
| 2026-11-16 | [Full dataset, all 216 recordings](results/full/FULL_NOTES.md) | Repeatable pulse-locked local motion; 1–2 mm ring around vessels moves more in step (replicated, p = 0.013), but not yet separable from other ~1 s motion; above/below hint did not replicate |
| 2026-11-16 | [Preliminary heartbeat check, recordings 0–21](results/PRELIM_NOTES.md) | ~75 bpm rhythm in discarded tissue motion (few µm); no vessel-specific local pulsation above a matched control yet |
