# Project Handoff, Conclusions and Future Work

**Status as of 2026-12-27 (23:40 local):** Active work on this project is **paused at a stable, tested milestone** so it can be resumed later or handed over cleanly. Course deliverables (`submission/`, Blackboard) were finalized and submitted on 2026-12-27 and are **out of scope for future repository changes** — do not modify or resubmit them unless the student explicitly requests it.

---

## 1. What this repository contains (two distinct tracks)

1. **Offline POS reproduction and benchmarks (quantitative, reproducible).**
   - Core POS implementation in `src/rppg_monitor/pos.py` (`pos_from_rgb`, `filter_hr_band`, `estimate_fft_hr`) following rPPG-Toolbox `POS_WANG.py` conventions.
   - Verified OSF-rPPG benchmark (63 full recordings from 43 experiment IDs, 69–136 s each):
     - Full-video POS **MAE = 8.38 bpm** (cluster-bootstrap 95% CI **5.82–11.24**), **RMSE = 14.59 bpm**, **Pearson r = 0.49**, MAPE 11.62%.
     - Naive constant baseline (always predict mean PR 74.75 bpm) MAE = 11.13 bpm; single-stage bandpass MAE = 8.60 bpm.
     - 20 s non-overlapping windows (228 windows): MAE = 8.16 bpm, RMSE = 13.91 bpm, r = 0.51.
   - Machine-readable numbers live in `results/osf_pos/summary_metrics.json` (with run manifest and script SHA-256 in `run_manifest.json`).
2. **Real-time webcam web monitor (`app/`, live pipeline in `src/rppg_monitor/tracker.py` and `realtime.py`): qualitative systems demo.**
   - Integrates server-side OpenCV capture, fixed skin-pixel masking, real-time POS + narrowband concentration/SNR gating, local MJPEG/JSON streaming, and optional Web Bluetooth chest-strap reference comparison.

---

## 2. Honest conclusion on the live monitor (why work stopped here)

**Conclusion:** the live monitor demonstrates end-to-end real-time feasibility and **can produce stretches of accurate readings under specific conditions**, but its accuracy is **not stable enough across sessions to be treated as a quantitative monitoring prototype**. Further blind tuning of gate thresholds was judged low-return and stopped.

Measured live runs on the final live algorithm (single participant, consumer USB webcam, BLE chest strap as reference — display/scoring only):

| Session | Lighting / posture context | Coverage (non-withheld) | In-coverage MAE vs BLE | Other facts |
|---|---|---|---|---|
| 120 s endurance (afternoon) | Daytime + room lamp; participant sitting normally | 81.7% (49/60) | 2.37 bpm | Longest withheld ~22 s; max single error 17.0 bpm |
| Night N1 (23:08) | Desk lamp **+ ceiling light** both on, diffuse fill | **100%** (30/30) | **2.11 bpm** (bias +0.21) | Max single error 6.6 bpm, 0 s withheld; face mean G ~130 |
| Night N2 (23:12) | Desk lamp **only** (close direct beam, specular highlights) | **13.3%** (4/30) | 1.07 bpm (**only 4 samples**) | ~52 s withheld; face mean G ~171 (brighter mean G, worse signal!); participant settling after switching light (BLE 108 → 76) |
| Other exploratory 60 s runs (23:00) | Lamp off / screen colour panel, room ceiling light still on (conditions confounded) | **0%** (0/30 each) | n/a (never locked) | Pipeline clean (0 discontinuities, 15.02 Hz); raw FFT peak wandered 59–131 bpm |

Key takeaways:
- **Average-brightness is not a sufficient quality descriptor.** Face mean green brightness of ~171 with directional lamp highlights produced far worse spectral concentration than ~130 with soft fill. Lighting **geometry** (shadow-edge gradients inside the fixed skin window) and **spectral colour** matter more than mean grey level.
- **Face distance affects lock probability.** Moving closer to the webcam enlarged the Haar face width from ~170 px to ~205–208 px and often coincided with rapid lock acquisition (more skin pixels in the fixed spatial average), while the displayed reading fluctuated when the participant moved again.
- **N2's MAE of 1.07 bpm on 13% coverage is NOT better than N1's 2.11 bpm on 100% coverage.** Never report in-coverage MAE without coverage (see ADR-0004).
- **Apparent "sudden drift" is partly estimator mechanics.** A 12 s sliding window retains transient motion for many seconds; spectral argmax switches from a weak cardiac peak to a stronger interference/harmonic peak; EMA tracking and the 4 s hold budget smooth or bridge that peak switch into a gradual-looking drift or stale hold. The device is effectively guessing a dominant frequency band in each window, not measuring a continuous analog channel.

---

## 3. Frozen contracts and guardrails (must read before editing)

- **Offline POS core frozen:** `src/rppg_monitor/pos.py` (`pos_from_rgb`, `filter_hr_band`, `estimate_fft_hr`) is kept unchanged to protect offline benchmark reproducibility.
- **Accepted ADRs are body-frozen:** [`docs/adr/0001`](./adr/0001-server-side-opencv-capture.md) through [`0004`](./adr/0004-reference-separation-paired-reporting.md) have `Status: Accepted` (accepted 2026-12-27). Their bodies are immutable. To change live capture source, skin mask policy, quality-gate thresholds, or reference handling:
  1. Draft a **new** ADR with `Status: Proposed` using [`docs/adr/TEMPLATE.md`](./adr/TEMPLATE.md).
  2. Explain trade-offs and link the ADR it would supersede.
  3. **Only the student (闫正)** may mark an ADR `Accepted`; then mark the old one `Superseded` (never delete or renumber it) and update [`docs/adr/README.md`](./adr/README.md).
- **Unified language:** [`GLOSSARY.md`](../GLOSSARY.md) defines terms such as 参考心率 (`_Avoid_: 绝对真值`), 拒报 (`_Avoid_: 崩溃`), 覆盖率 vs. 有效读数误差, and 离线基准复现 vs. 实时监测原型.
- **Local-only working files:** `AGENTS.md` (if present on the original machine) is gitignored and holds local environment rules and anti-regression history. `external/rPPG-Toolbox` is a local third-party checkout (gitignored, large — **67% of lines** when naive full-tree static analysis is run on the working tree).

### Verification suite to run on every resume or change

```bash
conda activate rppg-toolbox            # or any env with numpy, scipy, opencv-python installed from requirements.txt
python -m unittest discover -s tests -v   # expected: 8 tests pass
python app/server.py --self-test          # expected: SELF-TEST PASSED (opens NO camera)
python scripts/validate_live_contracts.py # expected: 4 PASS lines (ADR-0002 mask, ADR-0004 reference isolation, single clock owner, Windows exclusive port bind)
node --check app/static/app.js            # expected: exit 0 (if Node is installed)
```

---

## 4. Unparameterized confounding variables (known to exist, not yet quantitatively modelled)

These variables were **qualitatively identified** during exploratory sessions, but their exact quantitative transfer functions into rPPG error remain **unmeasured / unparameterized**:

1. **Illumination conditions (光照条件):**
   - Spectral power distribution (CCT / colour), lux at face, ratio of front-side fill to overhead light, and distance/angle of lamp from face.
   - Spatial brightness gradients and specular highlight area inside the skin window (spatial contrast, P95–P5 dynamic range).
   - Screen/auxiliary light contribution relative to room ambient (screen colour panel was too dim to dominate when ceiling light was on).
2. **Human activity and physiology (人体活动与生理状态):**
   - Rigid head translation, rotation, and distance to webcam (changes `face_box` width, anchor re-centering, and window content).
   - Non-rigid facial muscle motion (speech, smiling, chewing, swallowing) — previously observed to produce false cheek peaks around 45.6–61.3 bpm and dilute clean forehead pulse.
   - Real physiological changes (post-movement HR recovery, perfusion/vasoconstriction changes) — a wandering spectrum peak is not always an algorithm artefact; the true pulse can genuinely weaken in facial skin.
3. **Camera and driver variability (摄像头波动):**
   - In-camera UVC MJPEG compression artefacts (quantization noise on the order of the pulse amplitude).
   - Shutter/exposure stepping (`1/2^n` s: `-6` ≈ 1/64 s runs at ~15 fps on this camera; `-5` ≈ 1/32 s runs at ~30 fps) and auto-exposure/auto-gain hysteresis or hunting.
   - Mains-frequency flicker aliasing from LED/fluorescent lamps into the 0.85–2.5 Hz heart-rate band when exposure duration is not an integer multiple of mains half-period.
   - Browser background throttling / Sleeping Tabs freezing UI polls, and multi-process port sharing on Windows (both fixed in `app/server.py` and `app/static/app.js`, but relevant when comparing old recordings with new ones).
4. **Reference-side limitations:**
   - BLE chest strap HR itself smooths/lags rapid HR transitions and can momentarily misread during strap adjustment (e.g., 108 bpm transient on settling); finger pulse oximeters smooth over several seconds and were not time-synchronized in earlier manual logs.

---

## 5. Prioritized future work (how to restart productively)

When resuming — whether for a quantitative study, a new semester, or a new owner — **do not start by tuning `conc` / SNR thresholds on live sessions**. Follow this order:

### Phase 1 — Parameterize and log the environment (prerequisite for any quantitative claim)
1. Record metadata alongside every session in a structured CSV/JSON:
   - Lamp configuration (which lamps on, lamp-to-face distance and angle, estimated or lux-meter illuminance at face, colour temperature if known).
   - Camera state (shutter exposure value, gain, nominal vs. measured frame rate, brightness mean **and spatial contrast/std** inside `mask_rect`).
   - Geometry state (`face_box` width in px as a proxy for subject distance, `skin_ratio`, `motion` index).
2. Use a **repeated-trial factorial design** instead of single cherry-picked windows:
   - For example, ≥5 independent 60 s trials per lighting condition, recording full continuous traces and reference timestamps.
   - Report **distribution of per-trial MAE and coverage** (median + IQR, worst decile) rather than one best run.
3. Replace single-point MAE claims with **coverage–error curves**:
   - Sweep acquire/track thresholds on held-out recorded sessions to show trade-offs (e.g., at 50%, 70%, 90% coverage, what is MAE and 95th-percentile error?). Define a minimum usable coverage target (e.g., ≥80%) before comparing algorithms.

### Phase 2 — Stabilize the physical input before changing the model
1. **Coaxial diffuse illumination:** place a diffused ring light (or bounced soft light) near the webcam optical axis to minimize directional shadow edges inside the facial ROI.
2. **Remove in-camera MJPEG quantization noise:** test a camera or capture mode supporting uncompressed YUY2/NV12 over USB (verify actual frame rate and USB bandwidth), and lock shutter to a mains-period-compatible exposure (e.g., 1/50 s or 1/100 s for 50 Hz mains) with manual gain.
3. **Replay-before-live harness:**
   - Record synchronized uncompressed BGR frames + monotonic timestamps + concurrent reference HR to a local `.npz` (already gitignored via `*.npz`) so candidate algorithms can be compared offline on identical input without live-session confounds.

### Phase 3 — Representation and model upgrades (only after Phases 1–2)
1. **Facial landmark tracking instead of Haar geometry:** MediaPipe FaceMesh (or equivalent) to anchor anatomically stable forehead/cheek regions and isolate jaw/mouth motion. **Caution:** per-frame landmark warping can reintroduce pixel-selection/step noise — benchmark on recorded uncompressed buffers against the current fixed-pixel set before adopting.
2. **Deep-learning rPPG models (from rPPG-Toolbox or literature):** candidates to evaluate include PhysNet, EfficientPhys, or RhythmFormer (dependencies: PyTorch, GPU strongly recommended, pre-trained weights availability must be checked first).
   - Expect better performance *within* training distribution, but **domain shift** to an unseen consumer webcam, home lighting and skin tones can degrade them sharply.
   - Black-box models usually output a continuous waveform even on pure noise, so they require explicit uncertainty estimation or a separately calibrated quality gate to produce meaningful `--` withholding.
3. **Candidate public datasets with multi-lighting/motion protocols (currently untested in this repo — verify licenses and download size before use):** UBFC-rPPG (partial face slice only used so far), PURE, COHFACE, or MMPD. Never quote expected numbers on these datasets until actually measured and saved with a run manifest like `results/osf_pos/run_manifest.json`.

---

## 6. Quick start for a new owner / resumed session

1. Read in this order:
   - `README.md` (setup, offline benchmark numbers, live results and scope)
   - `docs/HANDOFF.md` (this file — what is proven, what failed, what is frozen, next steps)
   - `GLOSSARY.md` (shared terminology and `_Avoid_` labels)
   - `docs/adr/README.md` and `docs/adr/0001`–`0004` (frozen architecture decisions)
   - `docs/QUICKSTART.zh-CN.md` (Chinese step-by-step environment and launcher guide)
2. Set up Python (`pip install -r requirements.txt` inside a dedicated Conda/venv environment; do not install into system Python).
3. Run all four verification commands in Section 3 to confirm a healthy baseline before touching any code.
4. Run offline POS benchmark reproduction (with dataset download) via Section 2 of `README.md` if quantitative work is the goal; run `python app/server.py` (or double-click `run_webcam_app.bat` on Windows) only for qualitative integration demonstration.
