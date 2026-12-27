# rPPG POS Monitor — Contactless Heart Rate & Real-Time Webcam Demo

A self-contained implementation of **remote photoplethysmography (rPPG)** heart-rate estimation using the **Plane-Orthogonal-to-Skin (POS)** algorithm, with:

1. **A real-time browser GUI monitor** (`app/`) where the Python server captures your webcam directly via OpenCV (avoiding browser video re-encoding and tab throttling), tracks a stable skin-pixel region on your face, computes a POS pulse signal, and **withholds the reading (`--`) when signal quality is too poor** instead of displaying a plausible-looking guess.
2. **Reproducible offline benchmarks** on the public **OSF-rPPG** dataset (63 full recordings) plus a face-video demo script on **UBFC-rPPG**.

> **Disclaimer:** Research / educational software only. Not a medical device and must never be used for clinical diagnosis, dosage or triage.

> **Project status (2026-12-27): Active work paused at a stable milestone.** Offline POS benchmarks are the quantitative reference (OSF-rPPG 63 recordings: MAE 8.38 bpm); the live webcam page is a **qualitative systems-integration demo** that can produce accurate stretches under specific conditions but shows large run-to-run variability (0%–100% lock coverage across sessions). See **[`docs/HANDOFF.md`](docs/HANDOFF.md)** for conclusions, frozen contracts, unparameterized confounders and a prioritized restart/handoff roadmap.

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

1. Open `http://127.0.0.1:8765/` — preview and vitals start automatically (or click **Start Preview**). The page needs **no browser camera permission**: the Python server itself opens the webcam with OpenCV (DirectShow MJPEG on Windows, native fallback elsewhere) and streams preview frames via `/stream.mjpg` while serving live vitals at `/api/state`.
   - Close other apps (Zoom / Teams / another camera tool) before starting so the server can open the webcam. If camera index `0` is not your webcam, pass `--camera-index 1` (or `--camera-index 2`).
   - Optional legacy mode: `--no-camera` runs the server without opening hardware and accepts browser-posted JPEG frames on `POST /api/frame` (in server-camera mode `/api/frame` returns HTTP 409 so clock sources never mix).
2. Sit ~50–70 cm from the webcam, facing steady room light (a desk lamp in front works much better than a dim room). Face distance also matters: leaning slightly closer enlarges the face window and averages over more skin pixels, which strengthens narrowband concentration on weak signals. The green box is the smoothed face anchor and the three cyan boxes show reference skin regions; the POS signal is computed over a **fixed set of YCrCb skin pixels** inside the anchor (the pixel set is not re-selected every frame, avoiding mask-churn step artefacts).
3. Hold still for **~10 s** while the 12-second sliding buffer warms up.
4. Watch the quality badge (strict **acquire** → lenient **track** lock on POS):
   - **Acquisition** requires narrowband peak concentration `≥ 0.44` (power within ±4.5 bpm of peak over 50–145 bpm power), local sideband SNR `≥ 6.0 dB`, and consistent peaks for **1.5 s**.
   - **GOOD** (green) — locked and tracking cleanly.
   - **FAIR** (yellow) — locked with moderate SNR, following a sustained wide-spectrum peak shift, or holding during a brief dip.
   - **HOLDING** (yellow) — brief signal dip bridged by a leaky budget up to **4 s** before dropping lock.
   - **LOW · WITHHELD** (red) — reading replaced by **`--`** when no lock is present and concentration/SNR are insufficient, motion index is high (`motion_avg > 4.5`), or skin mask coverage collapses (`< 0.15`).
5. Optional reference comparison (never fed into the algorithm):
   - **Bluetooth HR strap (live, recommended):** click **Connect HR Strap (BLE)** and pick a standard Bluetooth Low Energy `heart_rate` strap. Requires Edge/Chrome on `http://127.0.0.1` (secure context) and Windows Bluetooth enabled. Shows live reference HR, signed difference and reference age; marks reference stale after 8 s without packets. Many straps allow only one Bluetooth host at a time (if pairing fails, pause iGPSPORT App / head unit briefly); the test strap here also worked while the phone app stayed connected.
   - **Manual oximeter PR:** type a finger-oximeter reading into **Oximeter PR** (labelled as manual / unsynchronised).
6. Click **Stop Preview** to pause browser video display; **close the server console window (or Ctrl+C)** to stop the server and release the webcam hardware.

**Privacy:** frames are captured by your local Python process, processed in RAM only, and **never written to disk or uploaded**. Only the MJPEG preview and numeric JSON travel over loopback (`127.0.0.1`) to the browser tab.

![Live rPPG monitor dashboard](docs/images/live_dashboard_demo.png)

*Live browser dashboard during a locked `GOOD` reading (84 bpm, POS mode `track`, concentration 0.58, local SNR 11.9 dB). The face interior is Gaussian-blurred solely for this repository screenshot; green anchor box and cyan reference skin boxes show real tracker geometry.*

### Run unit and server smoke tests

```bash
python -m unittest discover -s tests -v
python app/server.py --self-test
python scripts/validate_live_contracts.py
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

- **All three conditions had low spectral peak concentration (0.11–0.19)** under their offline concentration metric, which is why quality gating matters. (Note: the live monitor uses a different POS + periodogram pipeline with fixed-skin-pixel input and `conc ≥ 0.44` over a 50–145 bpm band, so these offline numbers are not numerically comparable to live tiles.)
- Dim full-clip HR (71.78 bpm) happened to sit near the pre-recording oximeter reading (68 bpm), but short 10 s windows jumped by SD **17.39 bpm**.
- Colored produced a spurious **47.27 bpm** full-clip peak with window SD **22.03 bpm**. **Confounds:** Colored was not a pure wavelength ablation — brightness, contrast and glasses condition also differed, and PR reference was manual.

---

## 4. Live monitor design, validation and measured limits

### Architecture and algorithm vs offline scripts

![Live rPPG monitor system architecture](docs/images/live_architecture.svg)

*System overview with source-line citations pinned to commit `d1a03fc` (generated with Archify, all validation and browser gates passed). Key boundaries: all camera frames stay in RAM inside one local Python process; BLE chest-strap reference stays on the browser side for display/scoring only and never feeds POS or peak selection. Architecture decisions and frozen gate contracts are documented in [`docs/adr/`](docs/adr/README.md) and [`GLOSSARY.md`](GLOSSARY.md).*

| Component | Offline scripts / datasets | Live web monitor (`app/`, `src/rppg_monitor/`) |
|---|---|---|
| Capture | Dataset files / `.npy` or MP4 frames | **Python server-side OpenCV `VideoCapture`** (~15 fps on test USB webcam), never re-encoded by browser canvas |
| Face & skin input | Static frame-0 box or dataset ROI columns | Haar frontal face + IoU preference, damped position/size EMA, slow anchor box; **fixed YCrCb skin-pixel index set** reused frame-to-frame (rebuilt only on >35 px head translation or reset) |
| Pulse signal & spectrum | Offline POS on full trace, zero-phase `filtfilt` | Causal 12 s sliding buffer of RGB means interpolated to uniform `fs`, `pos_from_rgb` (overlap-add mean POS) + 3rd-order 0.85–2.5 Hz bandpass, full-window Hann periodogram |
| Continuity handling | N/A | Resets buffer on **> 2.0 s** gap or non-monotonic clock |
| Output policy | Reports peak regardless of quality | **Strict acquire / lenient track**: acquire at `conc ≥ 0.44`, local SNR `≥ 6 dB`, 1.5 s debounce; track ±14 bpm with EMA, wide-peak shift following and 4 s leaky hold budget; withhold (`--`) on sustained noise, large motion or face loss |

Why server-side capture instead of browser `getUserMedia`? On the test webcam (`USB2.0 HD UVC`), browser `<video>` + canvas JPEG/PNG capture added non-uniform delivery intervals and re-compression, and Haar moving-box ROIs + per-frame skin-mask re-selection produced spurious 55–62 bpm locks even while BLE strap HR was ~80 bpm. Moving capture into the Python OpenCV thread and fixing the skin-pixel set eliminated that failure mode in live testing.

### Live validation results (measured, single participant, 2026-12-27 — not clinical accuracy)

Four live/recorded checks were run with a concurrently worn Bluetooth chest strap as reference (reference is display/scoring-only and never enters POS or peak selection):

1. **End-to-end live browser GUI test (60 s, server-side OpenCV capture, POS on fixed skin pixels):**
   - Two-second snapshots over 60 s: reading displayed on **26/30 samples (87% coverage)**.
   - In-coverage **MAE = 6.42 bpm** against concurrent BLE strap reading; **22/26 (85%) within ±10 bpm**.
   - Resting opening segment (~first 12 s of run): UI readings **75–81 bpm** vs BLE **77–79 bpm** (0–2 bpm error at most snapshots).
   - **Observed limitations:** during one rapid HR rise the tracker held ~66 bpm for ~4 s while BLE rose toward ~87 bpm (holding lag during motion/transition), and later briefly overestimated by ~7 bpm (88–93 vs ~82–86). Max single-sample error was 20.9 bpm.
2. **Uncompressed recorded-buffer replay (62 s session where BLE HR swung ~74 → 109 bpm):**
   - Offline simulation of the live tracker settings gave **83% coverage**, **6.75 bpm MAE** vs instantaneous interpolated BLE.
   - On pure Gaussian white-noise synthetic inputs, false locks were **3/60** in multi-trial offline checks (unit test bound ≤3/20).
3. **120 s live endurance run (foreground dashboard tab, BLE reference fresh on 60/60 samples, BLE range 73–92 bpm):**
   - **49/60 samples reported (81.7% coverage)**; longest single withheld span **~22 s** (t ≈ 48–68 s, where concentration dropped to 0.17–0.37 while strap HR fell 90 → 76 bpm, so the strict acquire gate correctly withheld rather than guessing).
   - In-coverage **MAE = 2.37 bpm**, mean bias **−0.11 bpm**, median error **−0.30 bpm**; **45/49 (92%) within ±5 bpm** and **48/49 (98%) within ±10 bpm**.
   - **Observed limitations:** one ~2 s transient spike at t ≈ 108 s reached **97.0 bpm vs strap 80 bpm (17.0 bpm max single-sample error)** during a momentary raw-spectrum jump before returning to ~82 bpm; first 60 s coverage was 80.0% (MAE 1.60 bpm) and last 60 s 83.3% (MAE 3.10 bpm), so accuracy is **not uniformly flat over time**. The dashboard UI value tracked the server state on every reported sample (rounded to integer bpm).
4. **Night-time indoor lighting scenarios (2 × 60 s, ~23:08–23:12 local time, desk lamp vs. ceiling light, glasses on, camera locked at exposure −6 / gain 12, zero buffer discontinuities, BLE reference fresh on 30/30 samples in both):**

   | Night scenario | Coverage | In-coverage MAE / bias | Within ±5 / ±10 bpm | Max abs error | Longest withheld span | Face mean G | BLE range |
   |---|---|---|---|---|---|---|---|
   | Desk lamp **+ ceiling light** both on | **30/30 (100%)** | **2.11 bpm / +0.21 bpm** | 93.3% / 100% | 6.6 bpm | 0 s | 127.1–135.9 | 74–88 bpm |
   | Desk lamp **only** (ceiling light off) | **4/30 (13.3%)** | 1.07 bpm / −0.07 bpm (only 4 samples!) | 100% / 100% (of 4) | 2.0 bpm | ~52 s | 167.0–176.6 | 76–108 bpm |

   - **Key observations (honest confounds included):** diffuse frontal/side fill from the desk lamp + ceiling fill gave the best live result of the session (100% coverage, MAE 2.11 bpm, tracking BLE down to 74 and back up). Turning off the ceiling light did **not** dim the face in average green — the close desk lamp beam made facial highlights brighter (mean G ~171 vs ~130) with harsher local specular/shadow contrast, and during the first ~8 s the participant had just walked back from the wall switch (strap HR fell 108 → 83 bpm). Raw FFT peaks wandered 74–119 bpm and were withheld by the strict acquire gate for ~52 s; once acquired in the final 8 s (t = 52–58 s), readings were very close to strap (75.2–79.0 vs 76–77 bpm).
   - This is a **real-world scenario comparison, not a single-variable lab ablation**: lamp angle/distance and settling motion differed alongside the ceiling-light switch. It also illustrates ADR-0004 in practice — N2's 1.07 bpm MAE on 13% coverage is **not** better performance than N1's 2.11 bpm MAE on 100% coverage. Illumination **geometry** (diffuse vs. directional/shadow edges inside the fixed skin window) mattered more than average brightness in these tests.

These numbers come from **one participant and one webcam session**; the chest strap itself smooths/lags rapid heart-rate changes. They demonstrate a working engineering prototype with honest withholding behaviour — **not** medical-device accuracy.

### Unit, server and ADR contract tests

`python -m unittest discover -s tests -v` runs **8 tests** (offline POS accuracy/sub-bin peak interpolation, clean-pulse lock, white-noise withholding, lock bridging of brief dips and drop on sustained noise, gap reset, face-loss flag, ROI geometry); `python app/server.py --self-test` tests HTTP endpoints without touching camera hardware. `python scripts/validate_live_contracts.py` runs offline synthetic checks for the accepted ADR contracts: fixed skin-pixel set identity `(mask_rect, mask_flat_idx)` never churns per frame or on small drift and rebuilds only after large displacement settling or reset (**ADR-0002**), and injecting reference-HR fields into estimator features changes none of its outputs (**ADR-0004**).

## 5. Repository layout

```text
GLOSSARY.md               # Domain glossary (unified language, no implementation details)
docs/adr/                 # Architecture decision records (README index + TEMPLATE + 0001-0004 live-pipeline ADRs)
app/
  server.py                 # stdlib HTTP server + server-side OpenCV capture thread, /stream.mjpg, /api/state, /api/reset, legacy /api/frame (--no-camera only; 409 in server-cam mode), exclusive port bind on Windows, --self-test
  static/                   # index.html, style.css, app.js (vanilla JS dashboard, MJPEG preview + overlay canvas + Web Bluetooth)
src/rppg_monitor/
  pos.py                    # POS core, detrend, HR-band filter, FFT HR + quality metrics
  tracker.py                # FaceSkinTracker: Haar + damped EMA anchor + fixed-pixel YCrCb skin mask
  realtime.py               # RealTimePOSEstimator: POS sliding buffer, conc/SNR gates, track & hold budget
scripts/
  fetch_osf_rppg.py         # Lightweight downloader for OSF color_signals + ground_truth
  run_osf_pos.py            # Full offline POS benchmark, baselines, bootstrap CIs and figures
  face_video_pos.py         # Offline face-video POS + oximeter reference MP4 renderer
  validate_live_contracts.py # Offline synthetic checks for ADR-0002 (fixed skin-pixel set) and ADR-0004 (reference isolation)
tests/
  test_pos_realtime.py      # Unit tests (8 tests: POS accuracy, lock, noise gating, hold/drop, reset, geometry)
results/
  osf_pos/                  # Verified OSF metrics JSON/CSV, manifest and figures
  lighting_summary.json     # Clean home-lighting summary (no thumbnails or personal paths)
  ubfc_face_demo_summary.json
docs/METHODS.md             # Algorithm and evaluation details
docs/HANDOFF.md             # Project pause conclusions, frozen contracts, unparameterized variables and restart roadmap
docs/images/                # Privacy-masked dashboard screenshot and Archify SVG architecture diagram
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
