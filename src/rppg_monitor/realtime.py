"""Real-time POS estimator with continuity guards and confidence gating ("know when not to speak")."""
import threading

import numpy as np

from .pos import pos_from_rgb, estimate_fft_hr

# Quality-gate thresholds calibrated on real UBFC-rPPG ROI traces vs. synthetic white/flicker noise.
# Clean real facial BVP windows typically score conc 0.50-0.70 and spectral SNR 17-21 dB, whereas
# pure Gaussian / illumination-flicker noise scores median conc ~0.23 and SNR ~9.5 dB.
POOR_MIN_CONC = 0.33
POOR_MIN_SNR = 11.0
GOOD_MIN_CONC = 0.40
GOOD_MIN_SNR = 13.0
GOOD_MAX_MOTION = 3.0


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

    def update(self, t_now, feats):
        """Append a frame observation and compute live estimate. Returns state dict for GUI."""
        with self.lock:
            if not feats.get("face_found") or feats.get("rgb") is None:
                # Leave last_t untouched so the next valid frame after a gap triggers a single clean reset.
                return self._state(warming=True, message="Face not detected — tracking paused", face_found=False)
            # Continuity guard: only reset on sustained tracking loss (>2.0 s) or non-monotonic clock.
            # Short 0.5-1 s frame-delivery hiccups are handled by linear interpolation onto t_uniform
            # (resetting a 10 s buffer on a 0.5 s hiccup would make warmup unreachable in real browsers).
            if self.last_t is not None and (t_now - self.last_t > 2.0 or t_now <= self.last_t):
                self.last_reset_dt = round(t_now - self.last_t, 3)
                self.times, self.rgb, self.motions, self.skin_ratios = [], [], [], []
                self.discontinuities += 1
            self.last_t = t_now
            self.times.append(float(t_now))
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
                return self._state(warming=True, message=f"Warming up: {span:.1f} / {self.min_warmup_s:.0f} s continuous signal")

            # Effective sampling rate from wall-clock timestamps, resampled uniformly for POS windows
            fs_est = (len(self.times) - 1) / span
            if fs_est < 9.0 or fs_est > 45.0:
                return self._state(warming=True, message=f"Unstable camera frame rate ({fs_est:.1f} Hz)")

            fs_grid = float(np.clip(fs_est, 10.0, 30.0))
            t_arr = np.array(self.times)
            rgb_arr = np.array(self.rgb)
            t_uniform = np.linspace(t_arr[0], t_arr[-1], int(span * fs_grid))
            rgb_uniform = np.stack([np.interp(t_uniform, t_arr, rgb_arr[:, c]) for c in range(3)], axis=1)

            bvp = pos_from_rgb(rgb_uniform, fs_grid)
            spec = estimate_fft_hr(bvp, fs_grid, hr_search_hz=(0.8, 3.0))

            recent_motions = self.motions[-int(min(len(self.motions), fs_est * 3)):]
            motion_avg = float(np.mean(recent_motions))
            skin_ratio = float(np.mean(self.skin_ratios[-int(min(len(self.skin_ratios), fs_est * 3)):]))
            mean_g = float(np.mean(rgb_uniform[:, 1]))

            conc = spec["peak_concentration"]
            snr = spec["snr_db"]

            # Quality gate: suppress low-confidence readings instead of outputting a misleading number
            low_reasons = []
            if mean_g < 28.0:
                low_reasons.append("too dark")
            if motion_avg > 5.0:
                low_reasons.append("motion too high")
            if conc < POOR_MIN_CONC or snr < POOR_MIN_SNR:
                low_reasons.append("weak periodicity")
            if skin_ratio < 0.15:
                low_reasons.append("skin ROI occluded")

            if low_reasons:
                quality = "poor"
                hr_out = None
                msg = "Low confidence (" + ", ".join(low_reasons) + ") — holding reading"
            elif conc >= GOOD_MIN_CONC and snr >= GOOD_MIN_SNR and motion_avg <= GOOD_MAX_MOTION:
                quality = "good"
                hr_out = spec["hr_bpm"]
                msg = "Tracking stable"
            else:
                quality = "fair"
                hr_out = spec["hr_bpm"]
                msg = "Fair confidence — stay still and face the light"

            # Downsample waveform for GUI (~150 points over last 6 s)
            tail_s = min(6.0, len(bvp) / fs_grid)
            n_tail = int(tail_s * fs_grid)
            wave_raw = bvp[-n_tail:] if n_tail > 2 else bvp
            idx = np.linspace(0, len(wave_raw) - 1, min(180, len(wave_raw))).astype(int)
            w_sel = wave_raw[idx]
            w_std = float(np.std(w_sel))
            wave_z = ((w_sel - np.mean(w_sel)) / (w_std + 1e-9)).round(3).tolist()

            return {
                "face_found": True,
                "buffer_s": round(span, 2),
                "fs": round(fs_grid, 2),
                "hr_bpm": hr_out,
                "raw_fft_hr": spec["hr_bpm"],
                "quality": quality,
                "message": msg,
                "peak_concentration": conc,
                "snr_db": snr,
                "bin_spacing_bpm": spec["bin_spacing_bpm"],
                "motion": round(motion_avg, 2),
                "skin_ratio": round(skin_ratio, 3),
                "mean_green": round(mean_g, 1),
                "waveform": wave_z,
                "freqs_bpm": spec["freqs_bpm"],
                "power_norm": spec["power_norm"],
                "peak_hr": spec["hr_bpm"],
            }

    def _state(self, warming, message, face_found=True):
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
            "mean_green": float(self.rgb[-1][1]) if self.rgb else 0.0,
            "waveform": [],
            "freqs_bpm": [],
            "power_norm": [],
            "peak_hr": None,
        }
