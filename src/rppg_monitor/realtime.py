"""Real-time POS/green BVP estimator with two-stage acquire->track lock and quality gating.

Design ("know when not to speak", but also do not flicker '--' once locked):
1. ACQUIRE: wide-band (0.8-3.0 Hz) search on both POS and Green BVP traces; lock onto the
   trace with higher spectral SNR when peak concentration >= 0.58 and SNR >= 11.0 dB.
2. TRACK: once locked, search a narrow +-18 bpm band around the current estimate and smooth
   with an EMA. Brief signal dips are bridged by a leaky-debt budget (max ~3.5 s of unresolved
   weak signal) rather than flashing '--' immediately. Sustained noise or loss of face drops
   the lock and returns to ACQUIRE / '--'.
"""
import threading

import numpy as np

from .pos import pos_from_rgb, filter_hr_band, estimate_fft_hr, narrow_track_hr_snr

ACQ_MIN_CONC = 0.58
ACQ_MIN_SNR = 11.0
TRACK_HALF_WIDTH_BPM = 18.0
TRACK_MIN_SNR = 11.5  # narrow peak power vs wide-band median noise floor (dB)
TRACK_GOOD_SNR = 14.0
TRACK_MAX_STEP_BPM = 12.0
TRACK_MAX_DEBT_S = 3.5


class RealTimePOSEstimator:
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
            self.locked_source = None
            self.lock_debt_s = 0.0

    def _clear_lock(self):
        self.locked_hr = None
        self.locked_source = None
        self.lock_debt_s = 0.0

    def update(self, t_now, feats):
        """Append one frame observation and return live state dict for GUI."""
        with self.lock:
            if not feats.get("face_found") or feats.get("rgb") is None:
                return self._pack_warm(False, "Face not detected — tracking paused")

            t_now = float(t_now)
            dt_step = 0.067
            reset_now = False
            # Reset only on sustained gap (>2 s) or non-monotonic clock; 0.5 s hiccups are interpolated
            if self.last_t is not None and (t_now - self.last_t > 2.0 or t_now <= self.last_t):
                self.last_reset_dt = round(t_now - self.last_t, 3)
                self.times, self.rgb, self.motions, self.skin_ratios = [], [], [], []
                self.discontinuities += 1
                self._clear_lock()
                reset_now = True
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
            rgb_arr = np.array(self.rgb)
            t_uniform = np.linspace(t_arr[0], t_arr[-1], int(span * fs_grid))
            rgb_uniform = np.stack([np.interp(t_uniform, t_arr, rgb_arr[:, c]) for c in range(3)], axis=1)

            bvp_pos = pos_from_rgb(rgb_uniform, fs_grid)
            bvp_green = filter_hr_band(rgb_uniform[:, 1], fs_grid)

            recent_n = int(min(len(self.motions), max(1, fs_est * 3)))
            motion_avg = float(np.mean(self.motions[-recent_n:]))
            skin_ratio = float(np.mean(self.skin_ratios[-recent_n:]))
            mean_g = float(np.mean(rgb_uniform[:, 1]))

            # Shared physical preconditions (too dark / too much motion / skin occluded)
            common_bad = []
            if mean_g < 28.0:
                common_bad.append("too dark")
            if motion_avg > 5.5:
                common_bad.append("motion too high")
            if skin_ratio < 0.15:
                common_bad.append("skin ROI occluded")

            # Stage 2: TRACK existing lock in a narrow band around locked_hr (best of POS / Green)
            if self.locked_hr is not None:
                hr_p, snr_p = narrow_track_hr_snr(bvp_pos, fs_grid, self.locked_hr, TRACK_HALF_WIDTH_BPM)
                hr_g, snr_g = narrow_track_hr_snr(bvp_green, fs_grid, self.locked_hr, TRACK_HALF_WIDTH_BPM)
                if snr_p >= snr_g:
                    cand_hr, cand_snr, src_use, trace_tr = hr_p, snr_p, "pos", bvp_pos
                else:
                    cand_hr, cand_snr, src_use, trace_tr = hr_g, snr_g, "green", bvp_green
                sp_plot = estimate_fft_hr(trace_tr, fs_grid, hr_search_hz=(0.8, 3.0))
                # Reject large outlier jumps (>15 bpm per frame), but let medium-SNR frames nudge
                # gently with smaller EMA gain so initial lock bias converges to true HR instead of sticking.
                tr_ok = (
                    not common_bad
                    and cand_hr is not None
                    and cand_snr >= TRACK_MIN_SNR
                    and abs(cand_hr - self.locked_hr) <= 15.0
                )
                src_label = "POS" if src_use == "pos" else "Green channel"
                if tr_ok:
                    self.locked_source = src_use
                    alpha = 0.35 if cand_snr >= TRACK_GOOD_SNR else 0.15
                    self.locked_hr = (1.0 - alpha) * self.locked_hr + alpha * cand_hr
                    self.lock_debt_s = max(0.0, self.lock_debt_s - 2.0 * dt_step)
                    holding = self.lock_debt_s > 0.05
                    quality = "fair" if (holding or cand_snr < TRACK_GOOD_SNR) else "good"
                    msg = (
                        f"Recovered brief dip — {src_label} lock stable"
                        if holding else f"Tracking locked via {src_label} — stay still"
                    )
                    return self._pack(
                        hr_out=round(self.locked_hr, 1), quality=quality, message=msg,
                        conc=sp_plot["peak_concentration"], snr=cand_snr,
                        motion_avg=motion_avg, skin_ratio=skin_ratio, mean_g=mean_g,
                        bvp=trace_tr, fs_grid=fs_grid, sp_plot=sp_plot,
                        mode="holding" if holding else "track", source=src_use,
                    )
                # Failed narrow-track check -> accumulate leaky debt
                self.lock_debt_s += dt_step
                if self.lock_debt_s < TRACK_MAX_DEBT_S:
                    return self._pack(
                        hr_out=round(self.locked_hr, 1), quality="fair",
                        message=f"Brief weak signal — holding {self.locked_hr:.0f} bpm ({self.lock_debt_s:.1f}/{TRACK_MAX_DEBT_S:.0f} s before dropping lock)",
                        conc=sp_plot["peak_concentration"], snr=cand_snr,
                        motion_avg=motion_avg, skin_ratio=skin_ratio, mean_g=mean_g,
                        bvp=trace_tr, fs_grid=fs_grid, sp_plot=sp_plot,
                        mode="holding", source=src_use,
                    )
                # Exceeded hold budget -> drop lock and try immediate re-acquire below
                self._clear_lock()

            # Stage 1: ACQUIRE in wide band across POS and Green, pick higher-SNR trace
            sp_pos = estimate_fft_hr(bvp_pos, fs_grid, hr_search_hz=(0.8, 3.0))
            sp_green = estimate_fft_hr(bvp_green, fs_grid, hr_search_hz=(0.8, 3.0))
            use_pos = sp_pos["snr_db"] >= sp_green["snr_db"]
            cand = sp_pos if use_pos else sp_green
            src = "pos" if use_pos else "green"
            trace_use = bvp_pos if use_pos else bvp_green
            src_label = "POS" if use_pos else "Green channel"

            if common_bad:
                msg = "Low confidence (" + ", ".join(common_bad) + ") — holding reading"
                return self._pack(
                    hr_out=None, quality="poor", message=msg,
                    conc=cand["peak_concentration"], snr=cand["snr_db"],
                    motion_avg=motion_avg, skin_ratio=skin_ratio, mean_g=mean_g,
                    bvp=trace_use, fs_grid=fs_grid, sp_plot=cand,
                    mode="acquire", source=src,
                )

            if cand["peak_concentration"] >= ACQ_MIN_CONC and cand["snr_db"] >= ACQ_MIN_SNR:
                self.locked_hr = cand["hr_bpm"]
                self.locked_source = src
                self.lock_debt_s = 0.0
                return self._pack(
                    hr_out=round(self.locked_hr, 1), quality="good",
                    message=f"Locked heart rate via {src_label} — tracking now active",
                    conc=cand["peak_concentration"], snr=cand["snr_db"],
                    motion_avg=motion_avg, skin_ratio=skin_ratio, mean_g=mean_g,
                    bvp=trace_use, fs_grid=fs_grid, sp_plot=cand,
                    mode="track", source=src,
                )

            msg = (
                f"Searching for stable pulse ({src_label}) — "
                f"conc {cand['peak_concentration']:.2f} / SNR {cand['snr_db']:.1f} dB below lock threshold"
            )
            return self._pack(
                hr_out=None, quality="poor", message=msg,
                conc=cand["peak_concentration"], snr=cand["snr_db"],
                motion_avg=motion_avg, skin_ratio=skin_ratio, mean_g=mean_g,
                bvp=trace_use, fs_grid=fs_grid, sp_plot=cand,
                mode="acquire", source=src,
            )

    def _pack(self, hr_out, quality, message, conc, snr, motion_avg, skin_ratio, mean_g, bvp, fs_grid, sp_plot, mode, source):
        tail_s = min(6.0, len(bvp) / fs_grid)
        n_tail = max(2, int(tail_s * fs_grid))
        wave_raw = bvp[-n_tail:] if n_tail > 2 else bvp
        idx = np.linspace(0, len(wave_raw) - 1, min(180, len(wave_raw))).astype(int)
        w_sel = wave_raw[idx]
        w_std = float(np.std(w_sel))
        wave_z = ((w_sel - np.mean(w_sel)) / (w_std + 1e-9)).round(3).tolist()
        return {
            "face_found": True,
            "buffer_s": round(self.times[-1] - self.times[0], 2),
            "fs": round(fs_grid, 2),
            "hr_bpm": hr_out,
            "raw_fft_hr": sp_plot.get("hr_bpm"),
            "quality": quality,
            "message": message,
            "peak_concentration": conc,
            "snr_db": snr,
            "bin_spacing_bpm": sp_plot.get("bin_spacing_bpm", 0.0),
            "motion": round(motion_avg, 2),
            "skin_ratio": round(skin_ratio, 3),
            "mean_green": round(mean_g, 1),
            "waveform": wave_z,
            "freqs_bpm": sp_plot.get("freqs_bpm", []),
            "power_norm": sp_plot.get("power_norm", []),
            "peak_hr": sp_plot.get("hr_bpm"),
            "mode": mode,
            "signal_source": source,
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
            "skin_ratio": float(np.mean(self.skin_ratios)) if self.skin_ratios else 0.0,
            "mean_green": round(float(self.rgb[-1][1]), 1) if self.rgb else 0.0,
            "waveform": [],
            "freqs_bpm": [],
            "power_norm": [],
            "peak_hr": None,
            "mode": "warmup",
            "signal_source": None,
            "lock_debt_s": 0.0,
        }
