# Methods and Implementation Notes

## 1. POS signal processing (`src/rppg_monitor/pos.py`)

Following Wang et al. (2017) and the `POS_WANG.py` / `post_process.py` conventions of rPPG-Toolbox:

1. Input: mean RGB sequence over skin regions, shape `(N, 3)` with sample rate `fs`.
2. Sliding backward-looking windows of `1.6 s` (`ceil(1.6 * fs)` samples) at stride 1 sample:
   - `C_n = segment / mean(segment)` (per-channel mean normalisation to remove DC and slow illumination).
   - Projection matrix `P = [[0, 1, -1], [-2, 1, 1]]`, giving two orthogonal-to-skin projections `s0`, `s1`.
   - Adaptive weight `alpha = std(s0) / std(s1)` (population std `ddof=0`), combined trace `h = s0 + alpha * s1`, de-meaned per window.
   - Overlap-add **summation** into `H` (each sample accumulated over all windows covering it).
3. Post-processing on `H`:
   - Smoothness-prior detrending (Tarvainen et al.) via sparse solve `(I + lambda^2 D2^T D2) z = H`, `lambda = 100`, `bvp = H - z`.
   - 1st-order Butterworth zero-phase band-pass `0.75–3.0 Hz` (`scipy.signal.filtfilt`).
4. Heart-rate readout (`estimate_fft_hr`):
   - Second detrend (`lambda = 100`) + 0.6–3.3 Hz 1st-order Butterworth band-pass.
   - `scipy.signal.periodogram` with rectangular window and `nfft = next_pow2(N)`.
   - Search band `0.8–3.0 Hz` (48–180 bpm) in the live monitor; offline OSF benchmark uses `0.6–3.3 Hz` search as configured in `run_osf_pos.py`.

## 2. Offline benchmark protocol (`scripts/run_osf_pos.py`)

- Dataset: OSF-rPPG (`color_signals` CSVs and `ground_truth` CSVs from https://osf.io/fdrbh/). Only lightweight text signals are downloaded (no videos, no pretrained deep models).
- ROI selection: first `3 * num_face_areas` columns from metadata line 1; background columns excluded. `run_osf_pos.py` also compares ROI area subsets (e.g. 10-area vs 14-area) — see `metrics_per_experiment.csv`.
- Ground-truth alignment: parsed `Date&Time` timestamps; interval `k = [end_k - 4, end_k]` where `end_k = 4 + (t_k - t_0)` because the dataset reports 4-second preceding average PR from the ChoiceMMed MD300C318 oximeter. Overlap-weighted mean reference over `[a, b]`.
- Windows: full recordings (min GT overlap coverage enforced) and non-overlapping 20 s blocks (`window_seconds = 20`). Overlapping / nested windows are reported explicitly as non-independent.
- Baselines:
  - Single global constant `c = mean` of the 63 full-recording reference means (`74.75 bpm`), applied to every recording/window.
  - Single-stage band-pass without POS chrominance projection (MAE 8.60 bpm on full recordings).
- Uncertainty: cluster bootstrap resampling experiment IDs (not individual windows) for 95% CIs, because multiple recordings share a subject/experiment.
- Sensitivity analyses: numeric-vs-timestamp sampling rate (`8.38` vs `8.383` bpm MAE), ±2 s ground-truth origin shift, ground-truth coverage threshold (`>= 99%` subset MAE 7.74 bpm).

## 3. Live monitor architecture (`src/rppg_monitor/` + `app/`)

**Note on differences from offline `pos_from_rgb`:** the live `src/rppg_monitor/pos.py` uses (a) **overlap-add mean** (`H / overlap_count`) instead of raw overlap-add sum, which removes the right-edge amplitude ramp on the most recent 1.6 s of a causal buffer, and (b) a **Hann window** in `periodogram` with adaptive concentration half-width `max(6 bpm, 2.2 * bin_spacing_bpm)` to reduce spectral leakage. `scripts/run_osf_pos.py` intentionally keeps the original rPPG-Toolbox sum + boxcar conventions so reported OSF benchmark numbers remain unchanged.

### 3.1 Skin region tracking (`tracker.py`)

- OpenCV Haar cascade `haarcascade_frontalface_default.xml` bundled in `cv2.data.haarcascades` (no network download).
- Frame downscaled to 320 px width for detection; full detection run on frame 1, then every 4th frame (`detect_every_n=4`) or after a 0.25 s stale interval.
- Candidate selection prefers highest IoU with the current box (tie-break by area) so it locks onto one person instead of jumping to background faces.
- Box smoothing with exponential moving average (`alpha = 0.35`); box retained up to `max_hold_s = 0.6 s` after last positive detection before declaring `face_found = False`.
- Three relative patches inside the face box `(x, y, w, h)`:
  - Forehead: centre `(0.50, 0.17)`, size `(0.36, 0.11)` — above eyebrows/glasses rims.
  - Left cheek (image left): centre `(0.26, 0.64)`, size `(0.21, 0.15)` — below eyeglass lenses, clear of nose bridge.
  - Right cheek (image right): centre `(0.74, 0.64)`, size `(0.21, 0.15)`.
- YCrCb skin gate per pixel: `Cr in [133, 178]`, `Cb in [77, 127]` (OpenCV channel order: channel 1 = Cr, channel 2 = Cb). Pixels passing the mask are averaged per patch; fallback to patch median colour when fewer than 15% pass.
- `skin_ratio` is the mean fraction of skin-mask pixels across the three patches; `motion` is mean absolute luminance difference on a downscaled frame proxy.

### 3.2 Real-time causal estimator (`realtime.py`)

- Maintains a 12 s sliding window of `(timestamp, RGB, motion, skin_ratio)` observations.
- Warm-up requires `span >= 10 s` and at least 40 accepted frames. Missing-face frames never update `last_t`, so they do not fabricate signal coverage.
- Continuity guard: buffer is cleared only when `t_now - last_t > 2.0 s` or timestamps go non-monotonic (`t_now <= last_t`). This 2.0 s threshold was calibrated during browser testing: occluded windows occasionally delivered 0.5–0.6 s frame hiccups, which previously wiped 8 s of good signal before warm-up could finish.
- Irregular wall-clock timestamps are resampled linearly onto a uniform `t_uniform` grid at `fs_grid = clip(measured_fps, 10, 30)` Hz, then run through the same `pos_from_rgb` core. Unlike offline scripts, only past and present samples are used.

### 3.3 Two-stage acquire → track state machine and calibration (`realtime.py`)

**Why two stages:** live testing by the owner showed occasional accurate readings (`conc ~0.2`, `SNR ~8.5 dB` in old pipeline) interleaved with long stretches of `LOW`. Pure single-frame wide-band re-search every 66 ms causes flicker between HR and `--`. Following standard oximeter logic (and ECE lock-loop intuition):

1. **Acquisition (`mode="acquire"`)**:
   - Computes **both** POS BVP and Green-channel band-passed BVP, and estimates wide-band (`0.8–3.0 Hz` = 48–180 bpm) spectrum for each.
   - Picks whichever trace has higher SNR and requires `peak_concentration >= 0.58` **and** `snr_db >= 11.0`.
   - Shared preconditions: `mean_green >= 28` (not too dark), `motion <= 5.5` (not moving hard), `skin_ratio >= 0.15`.
2. **Tracking (`mode="track"`)**:
   - Searches only a narrow **±18 bpm** band around current `locked_hr` on both POS and Green traces (picks higher SNR) and computes **narrow peak power vs. WIDE-band (48–180 bpm) median noise power** (`narrow_track_hr_snr`). (Using a narrow-band median denominator caused peak-lobe leakage to inflate the noise floor and underestimated track SNR.) Requires track `SNR >= 11.5 dB` (or `14 dB` for GOOD badge) and physiologic step limit `|candidate_hr - locked_hr| <= 12 bpm`.
   - Sub-bin frequency refinement: peak bin is refined by parabolic interpolation on log-power (`_parabolic_peak_bpm`) to remove FFT bin quantisation (~3.5 bpm steps at 12 s windows).
   - Smooths with SNR-adaptive EMA (`alpha = 0.35` when track `SNR >= 14 dB`, else `0.15`); rejects only large per-frame outlier jumps (`> 15 bpm`) so medium-SNR frames still pull an initially low/high lock toward the true HR instead of holding a biased value.
3. **Holding (`mode="holding"`) via leaky-debt budget**:
   - Each failed narrow-track frame (or motion/darkness precondition fail) adds `dt` to `lock_debt_s`; each passing track frame subtracts `2 * dt` (floored at 0).
   - While `lock_debt_s < 3.5 s`, keeps displaying `round(locked_hr, 1)` with badge **HOLDING** and a message stating seconds until lock drop. Sustained pure noise has narrow `SNR >= 11.5` pass rate well below 1/3, so debt grows monotonically and forces lock drop; clean real signal (track SNR ~17–20 dB on UBFC) passes nearly every frame and keeps debt near zero.
4. **Lock reset**: manual reset, face loss > 2 s / timestamp discontinuity, or debt exhaustion clears lock back to acquisition.

Calibration evidence (250 noise segments: half white Gaussian noise, half illumination drift; 150 clean pulse segments):
- Wide acquisition `conc >= 0.58, SNR >= 11` on POS-only: noise pass **~1.2–2.4%** vs clean pulse pass **~99%**.
- Adding POS-or-Green selector was tested under chrominance stress: with warm/red-heavy illumination (`pulse RGB ratio 2.0 : 1.0 : 0.5`, simulating warm indoor light white-balance shift) POS-only acquisition dropped to **16/60 (27%)**, while the POS/Green selector achieved **60/60 (100%)** with median HR error **1.0 bpm** (and 2.4% noise false acquisition). Similarly for non-standard blue-shifted pulse vectors POS-only dropped to **10%** vs **100%** for the selector.

Limitations (kept honest): concentration uses Hann-window periodogram with `nfft` zero-padding (spectral interpolation, not new independent resolution); `HOLDING` displays a held estimate that may be up to ~3.5 s old during signal dropouts.

## 4. Browser and local HTTP pitfalls (measured, with fixes)

Measured via Chrome DevTools Protocol on Microsoft Edge in an occluded Windows Remote Desktop session:

1. **`setInterval` clamping in hidden tabs**: measured tick spacing `[995, 1000, 997, ...]` ms when `document.visibilityState == "hidden"`, dropping capture to ~0.5–1 fps. Replaced window `setInterval` with a **Web Worker** timer (`setInterval` inside a Blob worker), which kept ~62–78 ms spacing (~13–15 Hz).
2. **`canvas.toBlob` async throttling**: in hidden tabs, `toBlob` callback latency jumped from ~3 ms to **1011–1126 ms** after ~8 seconds of continuous capture, while `drawImage` stayed 0–1 ms and `fetch` stayed 6–7 ms. Replaced `toBlob` with **synchronous `toDataURL('image/jpeg', 0.85)`** → `atob` → `Uint8Array` POST body. Capture throughput then remained 8–15 fps continuously.
3. **Python `http.server` socket delays**: default unbuffered `wfile` wrote HTTP status, each header and body as separate small TCP segments with Nagle enabled, interacting badly with delayed ACK. Fixed with `disable_nagle_algorithm = True` (`TCP_NODELAY`), `wbufsize = 65536`, explicit `flush()`, `Connection: close` on frame POSTs, and `request_queue_size = 64` (default backlog 5 can drop SYNs under bursts).
4. **Cold-start cost**: first `CascadeClassifier.detectMultiScale` call took ~1.4 s. Server pre-warms cascade inference on a dummy black image in `AppState.__init__` so live first-frame latency is ~3 ms (without face) or ~13–20 ms (with full POS computation).

## 5. Verification evidence summary

- Unit tests (`python -m unittest discover -s tests -v`): 8 tests covering clean sinusoid POS accuracy, off-grid sub-bin parabolic interpolation, 68 bpm clean pulse tracking, white-noise rejection, 5 s gap buffer reset, missing-face flag honesty, lock bridging of a 1.2 s dip plus drop-lock on 30 s sustained pure noise, and ROI geometry inside face box.
- HTTP self-test (`python app/server.py --self-test`): `/api/health`, static index, JPEG decode + gating on blank frame, `/api/reset` all pass.
- Direct HTTP pipeline test on UBFC uncompressed frames encoded to JPEG in memory: 6/6 sampled post-warmup windows produced readings with mean absolute difference **1.28 bpm** against interpolated oximeter reference (10–12 s overlapping windows on one stationary 20 s clip — an end-to-end plumbing check, **not** a benchmark MAE).
- Real Edge browser tests (CDP, zero console errors, Stop button verified to stop tracks):
  - Real webcam in a pitch-dark room (lights off, nobody in front of camera): stream ran at 8–15 fps, face detector reported `face_found = False`, monitor withheld HR (`--`, "Face not detected — tracking paused"), and Stop turned off tracks cleanly.
  - Real face stream from public UBFC-rPPG frames rendered into a `<canvas>` `captureStream` in Edge and posted as browser-encoded JPEGs to the unmodified production backend: after warm-up, monitor alternated between live estimates (**96–110 bpm**, matching the reference range ~100–108 bpm) and `LOW · WITHHELD` when window concentration/SNR dropped.
  - Remaining live check for the owner: sit in a lit room in front of the webcam and compare with a finger oximeter yourself (no accuracy claim made for your specific camera/skin/lighting until measured).
