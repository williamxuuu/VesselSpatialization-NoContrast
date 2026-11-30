# VesselSpatialization-NoContrast

**Cardiac pulsatility in the transcranial ultrasound signal that ULM discards.**

Ultrasound localization microscopy (ULM) removes slowly moving tissue with a temporal SVD ("clutter filtering") and
keeps only fast microbubble echoes. The discarded tissue signal still moves with every heartbeat. This repository
extracts that cardiac information on a CPU, from the raw channel data of
[Aleph Neuro's open `braindump` dataset](https://github.com/alephneuro/braindump):

1. **ECG-free cardiac gating.** The heartbeat is recovered from whole-slice tissue motion and tracked across all
   216 recordings, giving every frame a cardiac phase.
2. **Pulsatile flow map.** Locking the bubble Doppler velocity to that phase separates pulsatile (artery-like)
   flow from steady flow, pixel by pixel.
3. **Tissue–vessel coupling.** Heartbeat-locked tissue motion maps are tested against the vessel and
   pulsatile-flow maps, including a physical forward model of vessel pulsation, as a step toward mapping vessels
   without contrast.

![Pulsatile flow locked to the ECG-free cardiac phase](results/arterial_flow/arterial_flow.png)

## Key results

| | Result | Details |
| --- | --- | --- |
| Cardiac gating | 75 bpm tracked through all recordings without an ECG. Beat intervals agree inside recordings (0.82 s) and across recording boundaries (0.80 s). The local motion map is locked to the heartbeat (median repeatability 6.6 standard errors vs 0.5 for a 0.6 s control rhythm). | [cardiac_gating](results/cardiac_gating/) |
| Pulsatile flow | 27% of pixels show heartbeat-locked blood-velocity pulsation at $p < 0.001$ (control rhythm 0.2%). The map reproduces across the two halves of the session ($r = 0.84$). Five of ten vessels pulse strongly, up to 2 mm/s ($p < 10^{-10}$). | [arterial_flow](results/arterial_flow/) |
| Tissue–vessel coupling | Tissue pulses more strongly where blood flow pulses ($p = 0.011$ and $0.037$, held-out halves). A 1–2 mm ring around vessels moves more in step with the heartbeat (+0.29 µm, $p = 0.013$ on held-out recordings). | [arterial_flow](results/arterial_flow/), [cardiac_gating](results/cardiac_gating/) |
| Vessel localization from tissue motion | Not achieved in a single 2D plane. With the complete vessel map, a forward model of vessel pulsation predicts held-out tissue motion no better than misplaced vessel maps ($p = 0.70$), and a motion-only source scan is at chance. Pulse-timing maps are stable but not vessel-specific. | [forward_model](results/forward_model/), [pulse_timing](results/pulse_timing/) |

## Data

All analyses use the public `braindump` sample: one transcranial acquisition of a human brain with microbubbles
infused. It has 216 recordings of 240 frames at 222.4 Hz (about 4 minutes in total), a 2 MHz transmit frequency,
4 plane-wave angles and 1–4 cm depth. Raw IQ (about 475 MB per recording) is streamed from the public HDF5 with
HTTP range requests and never stored. Analyses use the central elevation plane ($y = 0$) on a
154 × 161 pixel grid (0.2 mm × 0.25 mm).

## Method

- **Beamforming.** A CPU delay-and-sum beamformer, written as one sparse matrix per transmit angle, ports the
  geometry of the reference GPU beamformer (`vsnc/beamform.py`).
- **Tissue and blood.** A temporal SVD per recording splits the top 24 of 240 components (tissue) from the rest
  (blood and bubbles).
- **Tissue motion.** Axial displacement from the lag-1 phase (Kasai estimator), with
  $c = 1600$ m/s and $f_0 = 2$ MHz (about 64 µm per radian):

$$d_t - d_{t-1} = \frac{c}{4\pi f_0}\,\arg\Big(\sum_{\text{kernel}} s^{*}_{t-1}\, s_t\Big)$$

- **Cardiac phase.** Systolic beats are detected as sharp drops in whole-slice displacement. Recordings are placed
  on one clock with a 75 ms dead time, missed beats are filled in, and each frame gets a phase
  $\varphi \in [0, 1)$ between consecutive beats (`vsnc/beat_phase.py`).
- **Heartbeat locking.** Per pixel, after bulk translation and uniform strain are removed, the first harmonic is

$$c(\mathbf{r}) = \frac{2}{N} \sum_t q(\mathbf{r}, t)\, e^{-i 2\pi \varphi_t}$$

  for tissue displacement or blood velocity $q$. Every analysis is repeated with a 0.6 s control rhythm on the same
  clock.
- **Statistics.**
  - Consistency across recordings uses the Rayleigh statistic $R = |\sum_r c_r|^2 / \sum_r |c_r|^2$, with
    $p \approx e^{-R}$.
  - Spatial tests are compared against the same vessel masks moved to random locations on the same map.
  - Held-out designs use the first and second halves of the session, or recordings 22–215 for replication.

## Installation

```bash
git clone https://github.com/williamxuuu/VesselSpatialization-NoContrast.git
cd VesselSpatialization-NoContrast
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Requires Python 3.9 or newer. No GPU is needed.

## Usage

```bash
bash scripts/run_extract.sh     # 1. stream and reduce all 216 recordings to features (work/features)
bash scripts/run_analysis.sh    # 2. cardiac phase, heartbeat-locked maps, bundle, analyses (results/)
bash scripts/run_blood.sh       # 3. heartbeat-locked bubble power and velocity (work/blood)
python -I scripts/analyze_arterial_flow.py --blood work/blood --bundle work/bundle --features work/features
```

- **Extraction** takes about 1–1.5 minutes per recording, mostly download time. It writes about 12 GB of features
  and uses about 6 GB of RAM; machines with less memory automatically use a compact mode (2.5 GB RAM, 3 GB disk).
- **The blood pass** takes 3–4 hours and writes about 0.9 GB.
- **Resuming:** every step can be resumed. Rerunning a command skips recordings that are already done.

## 3D on a GPU

`scripts/process_3d.py` processes the full volume under the probe's 8 element rows: 25 elevation planes × 154 depths ×
161 lateral positions, about 620,000 voxels per frame. For each recording it beamforms the volume on the GPU, splits
tissue and blood by SVD, and saves heartbeat-locked maps of tissue motion, blood velocity and blood power. It also saves
blood power after a stronger clutter filter (SVD components 96–180) together with its heartbeat locking.
`vsnc/beamform3d.py` reproduces the plane beamformer exactly at $y = 0$, and the 3D processing reproduces the 2D
tissue-motion and flow-pulsation maps.

```bash
pip install -r requirements-gpu.txt                                      # PyTorch with CUDA
python -I scripts/check_beamform3d.py configs/3d.toml --device cuda      # 3D vs plane beamformer at y = 0
python -I scripts/process_3d.py configs/3d.toml --start 0 --stop 1       # time one recording
sbatch scripts/slurm_3d.sbatch                                           # all 216 recordings as a SLURM array job
python -I scripts/analyze_3d.py --vols work/3d --out results/3d          # analysis (CPU, ~16 GB RAM)
```

- **Inputs.** The cardiac phase for every frame (`assets/beat_phase.npz`, from `scripts/cardiac_phase.py`) is
  included in the repository.
- **Outputs.** `work/3d/vol_NNN.npz` (float16, about 21 MB per recording, about 4.6 GB in total) plus `grid.npz` and
  `acq_config.json`. These stay out of git. `scripts/analyze_3d.py` reduces them to `results/3d/`: a figure, a
  `summary.json` and compact projections, all small enough to commit.
- **Memory.** Peak GPU memory is about 10 GB; lower `chunk_gb` in `configs/3d.toml` for smaller cards.
- **Resuming.** Recordings that are already done are skipped.

## Repository layout

```
configs/default.toml          acquisition source, slice grid, SVD cutoff, output folders
configs/3d.toml               volume grid and settings for the 3D pipeline
assets/beat_phase.npz         ECG-free cardiac phase for every frame (input to the 3D pipeline)
vsnc/                         library
  io.py                       streaming HDF5 reader and channel preprocessing
  beamform.py                 sparse-matrix CPU beamformer for one elevation plane
  beamform3d.py               PyTorch (GPU) beamformer for the full 3D volume
  features.py                 SVD tissue/blood split, per-recording features
  per_recording.py            per-recording displacement and heart-rate maps
  beat_phase.py               ECG-free beat detection and cardiac phase
  cardiac.py                  spectral tools, affine (bulk + uniform strain) removal
  vessel_tests.py             vessel masks, spatial tests, random-location nulls
  forward.py                  forward model of vessel pulsation, nulls, source scan
  plotting.py                 figure style
scripts/
  run_extract.sh              feature extraction for all recordings
  extract_features.py         full features (extract_features_lowmem.py: compact)
  per_recording_maps.py       per-recording heart-rate maps
  cardiac_phase.py            cardiac phase for every frame
  beat_locked_maps.py         heartbeat-locked local tissue motion
  build_bundle.py             collects per-recording outputs for the analyses
  run_blood.sh, extract_blood.py   heartbeat-locked bubble power and velocity
  run_analysis.sh             runs everything after extraction
  process_3d.py               3D beamforming and heartbeat-locked maps on a GPU
  check_beamform3d.py         3D vs plane beamformer consistency check
  analyze_3d.py               3D pulsatile flow, vessel map, tissue tests and stronger-filter test
  check_bubble_residue.py     does the stronger-filter signal follow bubble concentration across recordings?
  slurm_3d.sbatch             SLURM array-job template for the 3D pipeline
  rbc_pilot.py                central-plane pilot of bubble-flash suppression (median power)
  analyze_*.py                one script per results/ folder
results/
  cardiac_gating/             ECG-free heartbeat and heartbeat-locked motion
  arterial_flow/              pulsatile flow map and tissue tests against it
  motion_maps/                per-recording motion maps and vessel tests
  pulse_timing/               local pulse-arrival timing
  forward_model/              forward model of vessel pulsation and source scan
```

Each `results/` folder contains a write-up (`README.md`), the figure and a `summary.json` with every reported
number.

## Acknowledgments

The data and the reference beamforming geometry come from [Aleph Neuro](https://alephneuro.com)'s open
[`braindump`](https://github.com/alephneuro/braindump) release (MIT license).
