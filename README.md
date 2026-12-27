# rPPG POS Monitor — Contactless Heart Rate & Real-Time Webcam Demo

A self-contained implementation of **remote photoplethysmography (rPPG)** heart-rate estimation using the **Plane-Orthogonal-to-Skin (POS)** algorithm, with:

1. **A real-time browser GUI monitor** (`app/`) that opens your webcam, tracks the face and three skin regions live, computes a causal POS signal, and **withholds the reading (`--`) when signal quality is too poor** instead of displaying a plausible-looking guess.
2. **Reproducible offline benchmarks** on the public **OSF-rPPG** dataset (63 full recordings) plus a face-video demo script on **UBFC-rPPG**.

> **Disclaimer:** Research / educational software only. Not a medical device and must never be used for clinical diagnosis, dosage or triage.

---

## 1. Quick start — live webcam monitor

**Chinese step-by-step guide from scratch: [`docs/QUICKSTART.zh-CN.md`](docs/QUICKSTART.zh-CN.md)** (从零配置环境、双击启动、指标解释与故障排查).

Requirements: Python 3.10+ and a webcam. Only `numpy`, `scipy` and `opencv-python` are needed (the web server uses Python's built-in `http.server`, no Flask required).

```bash
# (Recommended) create an isolated environment in Anaconda Prompt / CMD
conda create -n rppg-monitor python=3.10 -y
conda activate rppg-monitor
cd /d <path-to-repo>
python -m pip install -r requirements.txt

# Start server and open the dashboard automatically at http://127.0.0.1:8765/
python app/server.py
```

**Double-click option on Windows:** **`run_webcam_app.bat`** automatically locates the `rppg-toolbox` or `rppg-monitor` Conda environment's `python.exe` (avoiding unrelated system PATH Pythons that lack OpenCV), checks imports, and keeps the console open on error so messages do not flash away.

### How to use the dashboard

1. Click **Start Camera** and allow browser camera access. Sit ~50–70 cm from the webcam, facing steady room light (avoid strong backlight).
2. The green box is the tracked face; the three cyan boxes are skin ROIs on the **forehead** and **left/right cheekbones below eyeglass rims**, filtered by a YCrCb skin-colour gate to exclude hair, eyebrows and frame edges.
3. Hold still for **~10 s** while the 12-second sliding buffer warms up.
4. Watch the quality badge (two-stage **acquire → track** lock):
   - **Acquisition** compares POS and Green-channel traces and locks only when periodicity is strong (`peak concentration ≥ 0.58` and `spectral SNR ≥ 11 dB`).
   - **GOOD** (green) — locked and tracking a narrow ±18 bpm band cleanly.
   - **FAIR** (yellow) — locked but signal is moderate.
   - **HOLDING** (yellow) — brief signal dip bridged by holding the last locked estimate (leaky budget up to **~3.5 s** before dropping lock).
   - **LOW · WITHHELD** (red) — reading replaced by **`--`** when no lock is present and periodicity is weak, motion is high (`> 5.5`), ROI is very dark (`mean green < 28`) or skin coverage is poor.
5. Optional reference comparison (never fed into the algorithm):
   - **Bluetooth HR strap (live, recommended):** click **Connect HR Strap (BLE)** and pick a standard Bluetooth Low Energy `heart_rate` strap. Requires Edge/Chrome on `http://127.0.0.1` (secure context) and Windows Bluetooth enabled. Shows live reference HR, signed difference and reference age; marks reference stale after 8 s without packets. Note that many straps allow only one Bluetooth host at a time — disconnect the strap from iGPSPORT App / head unit first.
   - **Manual oximeter PR:** type a finger-oximeter reading into **Oximeter PR** (labelled as manual / unsynchronised).
6. Click **Stop** to release the camera immediately.

**Privacy:** frames are posted only to `127.0.0.1` (your own machine), processed in RAM, and **never written to disk or uploaded**.

### Run unit and server smoke tests

```bash
python -m unittest discover -s tests -v
python app/server.py --self-test
```

---

## 2. Reproduce offline benchmarks

Install research dependencies (adds `matplotlib` and `pillow`):

```bash
pip install -r requirements-research.txt
```

### OSF-rPPG full benchmark (POS vs. baselines)

Downloads **only** `color_signals` and `ground_truth` text files from the public OSF repository (https://osf.io/fdrbh/, < 500 MB):

```bash
python scripts/fetch_osf_rppg.py --dest data/OSF-rPPG
python scripts/run_osf_pos.py --data-dir data/OSF-rPPG
```

Outputs are written to `results/osf_pos/` (`summary_metrics.json`, `metrics_per_experiment.csv`, `metrics_per_window.csv`, `run_manifest.json`, `figures/fig1..fig5.png`). Ground-truth intervals and sample rate are parsed from the dataset files; this script does not need deep-learning frameworks or pretrained weights.

### UBFC-rPPG face-video offline demo

Download UBFC-rPPG subject data yourself from the dataset authors (not redistributed here) and place a slice at `data/UBFC-rPPG/subject1/slice20s_data.npz` with `ground_truth.txt` beside it (or pass `--npz` and `--gt`). Requires `ffmpeg` on PATH (or pass `--ffmpeg`):

```bash
python scripts/face_video_pos.py --npz <slice20s_data.npz> --gt <ground_truth.txt> --ffmpeg ffmpeg
```

---

## 3. Verified results (measured, never extrapolated)

All numbers below come from saved run JSON/CSV files in `results/`.

### 3.1 OSF-rPPG benchmark (63 full recordings from 43 experiment IDs, 69–136 s each)

Reference ground truth: **ChoiceMMed MD300C318** pulse oximeter PR (4 s preceding average reported by the dataset), aligned to video timestamps with overlap-weighted averaging. POS uses rPPG-Toolbox conventions: 1.6 s overlapping windows (stride 1 sample), per-window mean division, projection `[[0,1,-1],[-2,1,1]]`, adaptive `alpha = std(s0)/std(s1)`, overlap-add summation, detrending (`lambda=100`), 0.75–3.0 Hz band-pass, then second detrend + 0.6–3.3 Hz band-pass before FFT.

| Metric (full recording) | POS | Global constant baseline (`c = 74.75 bpm`) | Single-stage bandpass |
|---|---:|---:|---:|
| MAE (bpm) | **8.38** (95% cluster-bootstrap CI: 5.82–11.24) | 11.13 | 8.60 |
| RMSE (bpm) | **14.59** | 14.61 | — |
| MAPE (%) | **11.62** | 15.25 | — |
| Pearson r | **0.487** | — | — |

Additional checks from the same run:

- **20 s non-overlapping windows** (n = 228 windows, nested inside the 63 recordings — not independent subjects): POS MAE **8.16 bpm** vs constant MAE **10.76 bpm**.
- **Subset with ground-truth coverage ≥ 99%** (n = 54): POS MAE **7.74 bpm**. Overall GT coverage ranges from 81.2% to 100% (9 recordings < 99%).
- **Timestamp alignment sensitivity** (shifting GT origin by ±2 s): full-recording MAE **8.40 / 8.39 bpm**.
- **Caveat on generalisation:** 63 recordings come from 43 experiment IDs (multiple cameras/sessions per subject), not 63 independent people. Results use offline zero-phase filtering (`filtfilt`); they are **not** real-time causal latency measurements.

![POS benchmark figures](results/osf_pos/figures/fig3_scatter.png)

### 3.2 Single-clip UBFC-rPPG face demo (`subject1`, 20.5 s uncompressed RGB slice, offline)

From `results/ubfc_face_demo_summary.json` (static Haar ROI ×1.5, offline non-causal POS):

- Full-clip POS HR **106.31 bpm** vs reference mean **101.40 bpm** (absolute difference **4.92 bpm**).
- 10 sliding 10 s windows: POS MAE **3.39 bpm** vs **constant window-mean MAE 1.67 bpm**.
- **Why show that honestly:** on one stationary 20 s clip the heart rate barely moves, so predicting a constant beats any spectral estimator. This is a sanity check of signal extraction, **not** evidence of cross-subject accuracy.

### 3.3 Home webcam lighting exploration (single participant, 45 s per condition)

From `results/lighting_summary.json`. Fixed cheekbone ROI, locked manual exposure (`-5`, ~29.88 Hz common resampling rate), **offline non-causal POS**. Reference finger-oximeter PR values were manual screen readings / participant estimate (not synchronised), so **no MAE is claimed**:

| Condition | Glasses | Full-clip POS HR (bpm) | Peak concentration | Peak SNR (dB) | 10 s window HR SD (bpm) | Approx. reference PR |
|---|---|---:|---:|---:|---:|---|
| Normal indoor light | Off | 65.65 | 0.112 | 6.12 | 18.83 | ~65–82 (centre ~75) |
| Dim (lamp off, screen only) | Off | **71.78** | 0.186 | 8.58 | 17.39 | 68 (pre-recording) |
| Colored gradient screen light | On | **47.27** | 0.151 | 8.99 | 22.03 | 67 (pre-recording) |

Key honest takeaways:

- **All three conditions had low spectral peak concentration (0.11–0.19)** under their offline concentration metric, which is why quality gating matters. (Note: the live monitor later switched to overlap-mean POS + Hann window where concentrations are on a higher scale and the acquisition threshold is `conc ≥ 0.58`, so these offline numbers are not numerically comparable to live tiles.)
- Dim full-clip HR (71.78 bpm) happened to sit near the pre-recording oximeter reading (68 bpm), but short 10 s windows jumped by SD **17.39 bpm**.
- Colored produced a spurious **47.27 bpm** full-clip peak with window SD **22.03 bpm**. **Confounds:** Colored was not a pure wavelength ablation — brightness, contrast and glasses condition also differed, and PR reference was manual.

---

## 4. What the live monitor actually does differently

| Component | Offline scripts / datasets | Live web monitor (`app/`, `src/rppg_monitor/`) |
|---|---|---|
| Face & ROI | Static frame-0 box or pre-extracted dataset ROI columns | Live Haar detection every 4 frames + IoU preference + EMA smoothing, 3 anatomical skin patches + YCrCb skin mask |
| Filtering / causality | Offline zero-phase `filtfilt` on full trace | Causal 12 s sliding buffer of live observations, uniform-time interpolation, POS + band-pass on buffer only |
| Continuity handling | N/A (fixed trace) | Resets buffer only after **> 2.0 s** gap or non-monotonic clock (short 0.5 s hiccups are interpolated, not discarded) |
| Output policy | Computes HR regardless of quality | **Two-stage lock + quality gate**: acquires best of POS / Green (conc ≥ 0.58, SNR ≥ 11 dB), tracks ±18 bpm with EMA smoothing and ~3.5 s hold budget, withholds (`--`) on sustained failure |

Real-time browser and Windows HTTP pitfalls solved while building this (documented in `docs/METHODS.md`):

- **Chromium background/occluded tab throttling** clamps `setInterval` to 1000 ms and stretches async `canvas.toBlob` to >1000 ms after ~8 s. The app therefore drives capture from a **Web Worker timer** and encodes frames with **synchronous `canvas.toDataURL`** converted to `Uint8Array`.
- **Python `http.server` TCP stalls**: `disable_nagle_algorithm = True` (`TCP_NODELAY`), buffered `wbufsize` responses with explicit `flush()`, `Connection: close` per frame POST, and `request_queue_size = 64` avoid multi-second Nagle/backlog stalls.

---

## 5. Repository layout

```text
app/
  server.py                 # stdlib HTTP server + OpenCV decode, /api/health, /api/reset, /api/frame, --self-test
  static/                   # index.html, style.css, app.js (vanilla JS dashboard, mirrored canvas overlay)
src/rppg_monitor/
  pos.py                    # POS core, detrend, HR-band filter, FFT HR + quality metrics
  tracker.py                # FaceSkinTracker: Haar + EMA + 3 skin ROIs + YCrCb skin mask
  realtime.py               # RealTimePOSEstimator: sliding buffer, continuity guard, quality gate
scripts/
  fetch_osf_rppg.py         # Lightweight downloader for OSF color_signals + ground_truth
  run_osf_pos.py            # Full offline POS benchmark, baselines, bootstrap CIs and figures
  face_video_pos.py         # Offline face-video POS + oximeter reference MP4 renderer
tests/
  test_pos_realtime.py      # Unit tests (POS accuracy, noise gating, gap reset, ROI geometry)
results/
  osf_pos/                  # Verified OSF metrics JSON/CSV, manifest and figures
  lighting_summary.json     # Clean home-lighting summary (no thumbnails or personal paths)
  ubfc_face_demo_summary.json
docs/METHODS.md             # Algorithm and evaluation details
run_webcam_app.bat          # One-click Windows launcher
```

---

## 6. License, third-party code and ethical use restrictions

**License: RAIL License v1.1** (see [`LICENSE`](LICENSE)). The POS core follows the windowing, projection and overlap-add conventions of `POS_WANG.py` from **rPPG-Toolbox**, which is distributed under the Responsible AI License (RAIL) v1.1. Under RAIL §3, redistribution must include the license text and downstream users are bound by its **use restrictions** (including restrictions on certain uses such as surveillance, criminal prediction, discriminatory or harmful uses — read `LICENSE` §3.2 for the binding text). Do not use this software for surveillance or clinical decision-making.

Third-party components and datasets:

- **rPPG-Toolbox** — Liu et al., *rPPG-Toolbox: Deep Learning Toolbox for Remote Physiological Signal Sensing*, arXiv:2210.00716 (2022). Licensed under RAIL v1.1. Used for POS post-processing conventions and benchmark conventions; not redistributed here.
- **OpenCV** (Apache-2.0) — face Haar cascade (`haarcascade_frontalface_default.xml`, bundled with `opencv-python`).
- **POS algorithm** — Wang, den Brinker, Stuijk & de Haan, *Algorithmic Principles of Remote PPG*, IEEE Transactions on Biomedical Engineering 64(7), 1479–1491 (2017).
- **OSF-rPPG dataset** — https://osf.io/fdrbh/ (download from official source; subject to its own terms).
- **UBFC-rPPG dataset** — third-party research dataset; download from the dataset authors' page. No face images or video frames from datasets are included in this repository.
