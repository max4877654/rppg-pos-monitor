"""Real-time POS estimator with narrowband concentration gating and leaky tracking budget.

Calibration notes (2026-12-27 webcam + BLE chest-strap controlled experiments):
- Live signal uses standard POS (`pos_from_rgb`, unchanged in `pos.py`) over a spatially stable
  skin-pixel ROI computed by `FaceSkinTracker` on uncompressed OpenCV camera frames.
  On live recordings, POS over fixed skin pixels tracked BLE HR dynamics (74 -> 109 -> 91 bpm)
  substantially better than single-channel Green over moving cheek/forehead rectangles.
- Spectrum: full-window Hann periodogram on 0.85-2.5 Hz bandpassed POS (avoids coarse Welch
  sub-window variance); peak refined with parabolic log-power interpolation.
- Quality metrics: narrowband concentration = power within +-4.5 bpm of peak divided by total
  power in 50-145 bpm; local sideband SNR = peak power vs median power in +-16 bpm neighbourhood
  excluding the +-4.5 bpm core (immune to other peaks further away in the band).
- Strict acquire, lenient track: ACQUIRE requires conc >= 0.44, local SNR >= 6.0 dB and a 1.5 s
  consistency debounce so band-limited noise does not lock. TRACK uses conc >= 0.24 with a 4 s
  leaky debt budget and a controlled wide-peak follow to bridge brief dips and follow real HR
  changes; sustained noise drops lock to '--'.
"""
import threading

import numpy as np
from scipy import signal

from .pos import detrend, pos_from_rgb

BAND_LO_HZ = 0.85
BAND_HI_HZ = 2.5

ACQ_MIN_CONC = 0.44
ACQ_MIN_SNR = 6.0
ACQ_DEBOUNCE_S = 1.5
ACQ_CLUSTER_TOL_BPM = 4.5

TRACK_HALF_WIDTH_BPM = 14.0
TRACK_MIN_CONC = 0.24
TRACK_MIN_SNR = 3.0
TRACK_MAX_DEBT_S = 4.0
JUMP_FOLLOW_CONC = 0.34
JUMP_FOLLOW_MAX_DIFF_BPM = 25.0


def _bvp_from_rgb(rgb_w, fs):
    y = pos_from_rgb(rgb_w, fs)
    scale = float(np.mean(np.abs(y))) + 1e-9
    yd = detrend(y / scale, 100.0)
    nyq = fs / 2.0
    hi = min(BAND_HI_HZ, fs * 0.45)
    if hi <= BAND_LO_HZ or len(yd) < 20:
        return np.zeros_like(yd)
    b, a = signal.butter(3, [BAND_LO_HZ / nyq, hi / nyq], btype="bandpass")
    return signal.filtfilt(b, a, yd)


def _spec_features(yf, fs, center=None, half_w=TRACK_HALF_WIDTH_BPM):
    """Full-window Hann periodogram -> peak HR, local SNR (dB), narrowband concentration, plot spectrum."""
    n = len(yf)
    empty = {"hr": None, "snr": 0.0, "conc": 0.0, "fw": [], "pn": []}
    if n < int(4 * fs):
        return empty
    f, p = signal.periodogram(yf, fs=fs, window="hann", nfft=16384, detrend=False)
    fb = f * 60.0
    wide = (fb >= 50.0) & (fb <= 145.0)
    if not np.any(wide) or np.sum(p[wide]) <= 0:
        return empty

    if center is None:
        m = (fb >= 53.0) & (fb <= 140.0)
    else:
        m = (fb >= max(53.0, center - half_w)) & (fb <= min(140.0, center + half_w))
    if not np.any(m) or np.sum(p[m]) <= 0:
        return empty

    fm, pm = fb[m], p[m]
    k = int(np.argmax(pm))
    pk = float(fm[k])
    if 0 < k < len(fm) - 1:
        y0 = np.log(max(float(pm[k - 1]), 1e-18))
        y1 = np.log(max(float(pm[k]), 1e-18))
        y2 = np.log(max(float(pm[k + 1]), 1e-18))
        den = y0 - 2.0 * y1 + y2
        if abs(den) > 1e-12:
            pk = float(fm[k] + np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5) * float(fm[1] - fm[0]))

    pk_p = float(pm[k])
    side = ((fb >= pk - 16.0) & (fb <= pk + 16.0)) & (np.abs(fb - pk) > 4.5)
    noise_loc = float(np.median(p[side])) if np.any(side) else float(np.median(p[wide]))
    snr_loc = float(10.0 * np.log10((pk_p + 1e-18) / (noise_loc + 1e-18)))
    conc_w = float(np.sum(p[np.abs(fb - pk) <= 4.5]) / (np.sum(p[wide]) + 1e-18))

    fw_w = fb[wide]
    pw_w = p[wide]
    step = max(1, len(fw_w) // 100)
    pn = (pw_w[::step] / (float(np.max(pw_w)) + 1e-18)).round(4).tolist()
    return {
        "hr": round(pk, 2), "snr": round(snr_loc, 2), "conc": round(conc_w, 4),
        "fw": np.round(fw_w[::step], 2).tolist(), "pn": pn,
    }


class RealTimePOSEstimator:
    """Live POS estimator: strict acquire + lenient track with leaky debt budget."""

    def __init__(self, window_s=12.0, min_warmup_s=10.0):
        self.window_s = float(window_s)
        self.min_warmup_s = float(min_warmup_s)
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        with self.lock:
            self.times = []
            self.rgb = []
            self.motions = []
            self.skin_ratios = []
            self.last_t = None
            self.discontinuities = 0
            self.last_reset_dt = None
            self.locked_hr = None
            self.locked_source = "pos"
            self.lock_debt_s = 0.0
            self.pending = []

    def _clear_lock(self):
        self.locked_hr = None
        self.lock_debt_s = 0.0

    def update(self, t_now, feats):
        """Append one frame observation and return live state dict for GUI."""
        with self.lock:
            if not feats.get("face_found") or feats.get("rgb") is None:
                return self._pack_warm(False, "Face not detected — tracking paused")

            t_now = float(t_now)
            dt_step = 0.067
            if self.last_t is not None and (t_now - self.last_t > 2.0 or t_now <= self.last_t):
                self.last_reset_dt = round(t_now - self.last_t, 3)
                self.times, self.rgb, self.motions, self.skin_ratios = [], [], [], []
                self.discontinuities += 1
                self._clear_lock()
                self.pending = []
            elif self.last_t is not None:
                dt_step = float(min(0.25, max(0.02, t_now - self.last_t)))
            self.last_t = t_now

            self.times.append(t_now)
            self.rgb.append(list(feats["rgb"]))
            self.motions.append(float(feats.get("motion", 0.0)))
            self.skin_ratios.append(float(feats.get("skin_ratio", 1.0)))

            cutoff = t_now - self.window_s
            while self.times and self.times[0] < cutoff:
                self.times.pop(0)
                self.rgb.pop(0)
                self.motions.pop(0)
                self.skin_ratios.pop(0)

            span = self.times[-1] - self.times[0] if len(self.times) > 1 else 0.0
            if span < self.min_warmup_s or len(self.times) < 40:
                return self._pack_warm(True, f"Warming up: {span:.1f} / {self.min_warmup_s:.0f} s continuous signal")

            fs_est = (len(self.times) - 1) / span
            if fs_est < 8.0 or fs_est > 45.0:
                self._clear_lock()
                return self._pack_warm(True, f"Unstable camera frame rate ({fs_est:.1f} Hz)")

            fs_grid = float(np.clip(fs_est, 10.0, 30.0))
            t_arr = np.array(self.times)
            tu = np.linspace(t_arr[0], t_arr[-1], max(16, int(span * fs_grid) + 1))
            Xw = np.array([np.interp(tu, t_arr, [row[c] for row in self.rgb]) for c in range(3)]).T
            yf = _bvp_from_rgb(Xw, fs_grid)

            sw = _spec_features(yf, fs_grid)
            recent_n = int(min(len(self.motions), max(1, round(fs_est * 3))))
            motion_avg = float(np.mean(self.motions[-recent_n:]))
            skin_ratio = float(np.mean(self.skin_ratios[-recent_n:]))
            common_bad = skin_ratio < 0.15 or motion_avg > 4.5

            # ---- TRACK ----
            if self.locked_hr is not None:
                st = _spec_features(yf, fs_grid, center=self.locked_hr, half_w=TRACK_HALF_WIDTH_BPM)
                tok = (
                    not common_bad and st["hr"] is not None
                    and sw["conc"] >= TRACK_MIN_CONC and st["conc"] >= TRACK_MIN_CONC * 0.85
                    and st["snr"] >= TRACK_MIN_SNR and abs(st["hr"] - self.locked_hr) <= 13.6
                )
                follow_wide = (
                    not tok and not common_bad
                    and sw["conc"] >= JUMP_FOLLOW_CONC and sw["snr"] >= ACQ_MIN_SNR
                    and abs(sw["hr"] - self.locked_hr) <= JUMP_FOLLOW_MAX_DIFF_BPM
                )
                if tok:
                    alpha = 0.14 if st["snr"] >= 5.0 else 0.08
                    self.locked_hr += alpha * float(np.clip(st["hr"] - self.locked_hr, -4.0, 4.0))
                    self.lock_debt_s = max(0.0, self.lock_debt_s - 2.0 * dt_step)
                    holding = self.lock_debt_s > 0.05
                    quality = "fair" if (holding or st["snr"] < 5.0) else "good"
                    msg = "Tracking facial skin POS pulse" if not holding else "Brief dip bridged — holding lock"
                    return self._pack(
                        True, round(self.locked_hr, 1), quality, msg,
                        conc=st["conc"], snr=st["snr"], motion_avg=motion_avg, skin_ratio=skin_ratio,
                        bvp=yf, fs_grid=fs_grid, sp_plot=sw, mode="holding" if holding else "track",
                    )
                if follow_wide:
                    self.locked_hr += 0.15 * float(np.clip(sw["hr"] - self.locked_hr, -6.0, 6.0))
                    self.lock_debt_s = max(0.0, self.lock_debt_s - dt_step)
                    holding = self.lock_debt_s > 0.05
                    return self._pack(
                        True, round(self.locked_hr, 1), "fair" if holding else "good",
                        f"Following pulse shift ({sw['hr']:.0f} bpm candidate)" if not holding else "Bridging brief dip",
                        conc=sw["conc"], snr=sw["snr"], motion_avg=motion_avg, skin_ratio=skin_ratio,
                        bvp=yf, fs_grid=fs_grid, sp_plot=sw, mode="holding" if holding else "track",
                    )

                self.lock_debt_s += dt_step
                if self.lock_debt_s <= TRACK_MAX_DEBT_S:
                    return self._pack(
                        True, round(self.locked_hr, 1), "fair",
                        f"Brief weak signal — holding {self.locked_hr:.0f} bpm ({self.lock_debt_s:.1f}/{TRACK_MAX_DEBT_S:.0f} s)",
                        conc=sw["conc"], snr=sw["snr"], motion_avg=motion_avg, skin_ratio=skin_ratio,
                        bvp=yf, fs_grid=fs_grid, sp_plot=sw, mode="holding",
                    )
                self._clear_lock()
                self.pending = []

            # ---- ACQUIRE ----
            pk, snr, conc = sw["hr"], sw["snr"], sw["conc"]
            acq_ok = not common_bad and pk is not None and conc >= ACQ_MIN_CONC and snr >= ACQ_MIN_SNR
            if acq_ok:
                self.pending.append((t_now, pk))
                self.pending = [(tt, hh) for tt, hh in self.pending if t_now - tt <= ACQ_DEBOUNCE_S + 0.6]
                cluster = [(tt, hh) for tt, hh in self.pending if abs(hh - pk) <= ACQ_CLUSTER_TOL_BPM]
                self.pending = cluster
                elapsed = cluster[-1][0] - cluster[0][0] if len(cluster) >= 2 else 0.0
                if len(cluster) >= 4 and elapsed >= ACQ_DEBOUNCE_S:
                    self.locked_hr = float(np.median([h for _, h in cluster]))
                    self.lock_debt_s = 0.0
                    self.pending = []
                    return self._pack(
                        True, round(self.locked_hr, 1), "good",
                        f"Locked facial skin POS pulse at {self.locked_hr:.0f} bpm",
                        conc=conc, snr=snr, motion_avg=motion_avg, skin_ratio=skin_ratio,
                        bvp=yf, fs_grid=fs_grid, sp_plot=sw, mode="track",
                    )
                return self._pack(
                    True, None, "poor",
                    f"Verifying candidate {pk:.0f} bpm ({elapsed:.1f}/{ACQ_DEBOUNCE_S:.1f} s consistency)...",
                    conc=conc, snr=snr, motion_avg=motion_avg, skin_ratio=skin_ratio,
                    bvp=yf, fs_grid=fs_grid, sp_plot=sw, mode="acquire",
                )

            self.pending = []
            msg = "Signal weak or motion high — hold still" if common_bad else f"Searching pulse — conc {conc:.2f}, local SNR {snr:.1f} dB"
            return self._pack(
                True, None, "poor", msg,
                conc=conc, snr=snr, motion_avg=motion_avg, skin_ratio=skin_ratio,
                bvp=yf, fs_grid=fs_grid, sp_plot=sw, mode="acquire",
            )

    def _pack(self, face_found, hr_out, quality, message, conc, snr, motion_avg, skin_ratio, bvp, fs_grid, sp_plot, mode):
        tail_s = min(6.0, len(bvp) / fs_grid)
        n_tail = max(2, int(tail_s * fs_grid))
        wave_raw = bvp[-n_tail:] if n_tail > 2 else bvp
        idx = np.linspace(0, len(wave_raw) - 1, min(180, len(wave_raw))).astype(int)
        w_sel = wave_raw[idx]
        w_std = float(np.std(w_sel))
        wave_z = ((w_sel - np.mean(w_sel)) / (w_std + 1e-9)).round(3).tolist()
        return {
            "face_found": bool(face_found),
            "buffer_s": round(self.times[-1] - self.times[0], 2) if self.times else 0.0,
            "fs": round(fs_grid, 2),
            "hr_bpm": hr_out,
            "raw_fft_hr": sp_plot.get("hr"),
            "quality": quality,
            "message": message,
            "peak_concentration": conc,
            "snr_db": snr,
            "bin_spacing_bpm": round(60.0 / max(1.0, self.times[-1] - self.times[0]), 2) if self.times else 0.0,
            "motion": round(motion_avg, 2),
            "skin_ratio": round(skin_ratio, 3),
            "mean_green": round(float(self.rgb[-1][1]), 1) if self.rgb else 0.0,
            "waveform": wave_z,
            "freqs_bpm": sp_plot.get("fw", []),
            "power_norm": sp_plot.get("pn", []),
            "peak_hr": sp_plot.get("hr"),
            "mode": mode,
            "signal_source": "pos",
            "lock_debt_s": round(self.lock_debt_s, 2),
        }

    def _pack_warm(self, face_found, message):
        span = (self.times[-1] - self.times[0]) if len(self.times) > 1 else 0.0
        return {
            "face_found": bool(face_found),
            "buffer_s": round(span, 2),
            "fs": 0.0,
            "hr_bpm": None,
            "raw_fft_hr": None,
            "quality": "warming",
            "message": message,
            "peak_concentration": 0.0,
            "snr_db": 0.0,
            "bin_spacing_bpm": 0.0,
            "motion": 0.0,
            "skin_ratio": round(float(np.mean(self.skin_ratios)), 3) if self.skin_ratios else 0.0,
            "mean_green": round(float(self.rgb[-1][1]), 1) if self.rgb else 0.0,
            "waveform": [],
            "freqs_bpm": [],
            "power_norm": [],
            "peak_hr": None,
            "mode": "warmup",
            "signal_source": None,
            "lock_debt_s": 0.0,
        }
