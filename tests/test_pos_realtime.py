"""Unit tests for POS signal processing, real-time quality gating and ROI geometry.

Run from repository root:
    python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rppg_monitor.pos import pos_from_rgb, estimate_fft_hr  # noqa: E402
from rppg_monitor.realtime import RealTimePOSEstimator  # noqa: E402
from rppg_monitor.tracker import FaceSkinTracker  # noqa: E402


class TestPOSCore(unittest.TestCase):
    def test_clean_sinusoid_hr(self):
        fs = 30.0
        t = np.arange(int(20 * fs)) / fs
        f = 72.0 / 60.0
        rgb = 128.0 + np.outer(np.sin(2 * np.pi * f * t), [1.1, 2.4, 1.4])
        bvp = pos_from_rgb(rgb, fs)
        spec = estimate_fft_hr(bvp, fs)
        self.assertIsNotNone(spec["hr_bpm"])
        self.assertLess(abs(spec["hr_bpm"] - 72.0), 3.0)
        self.assertGreater(spec["peak_concentration"], 0.6)

    def test_offgrid_sub_bin_interpolation(self):
        # 12 s at 15 Hz with nfft=256 gives bin spacing 3.5156 bpm; bins near 75.6 bpm are
        # 73.83 and 77.34 bpm, so without sub-bin interpolation error is ~1.8 bpm.
        fs = 15.0
        t = np.arange(int(12 * fs)) / fs
        f = 75.6 / 60.0
        rgb = 130.0 + np.outer(np.sin(2 * np.pi * f * t), [0.8, 1.6, 0.9])
        spec = estimate_fft_hr(pos_from_rgb(rgb, fs), fs)
        self.assertIsNotNone(spec["hr_bpm"])
        self.assertLess(abs(spec["hr_bpm"] - 75.6), 0.8, f"Sub-bin interpolation failed: {spec['hr_bpm']}")


class TestRealtimeGate(unittest.TestCase):
    def test_clean_pulse_estimated(self):
        fs = 15.0
        rng = np.random.default_rng(0)
        est = RealTimePOSEstimator()
        out = None
        for k in range(int(14 * fs)):
            t = k / fs
            pulse = 2.2 * np.sin(2 * np.pi * (68 / 60.0) * t)
            rgb = 120.0 + pulse * np.array([1.0, 1.2, 0.8]) + rng.normal(0, 0.15, 3)
            out = est.update(t, {"face_found": True, "rgb": list(rgb), "motion": 0.2, "skin_ratio": 0.85})
        self.assertIn(out["quality"], ("good", "fair"))
        self.assertIsNotNone(out["hr_bpm"])
        self.assertLess(abs(out["hr_bpm"] - 68.0), 4.0)

    def test_white_noise_mostly_withheld(self):
        fs = 15.0
        rng = np.random.default_rng(123)
        n_pass = 0
        trials = 20
        for i in range(trials):
            est = RealTimePOSEstimator()
            out = None
            base = rng.uniform(80, 140)
            for k in range(int(12 * fs)):
                t = k / fs
                rgb = rng.normal(base, 0.5, 3)
                out = est.update(t, {"face_found": True, "rgb": list(rgb), "motion": 0.2, "skin_ratio": 0.85})
            if out["hr_bpm"] is not None:
                n_pass += 1
        self.assertLessEqual(n_pass, 3, f"Too many false readings on pure noise: {n_pass}/{trials}")

    def test_gap_resets_buffer(self):
        fs = 15.0
        est = RealTimePOSEstimator()
        t = 100.0
        for k in range(int(11 * fs)):
            t = 100.0 + k / fs
            est.update(t, {"face_found": True, "rgb": [120, 121, 122], "motion": 0.1, "skin_ratio": 0.8})
        # Face missing for 5 seconds -> next frame must clear stale buffer
        est.update(t + 5.0, {"face_found": False, "rgb": None})
        out = est.update(t + 5.06, {"face_found": True, "rgb": [120, 121, 122], "motion": 0.1, "skin_ratio": 0.8})
        self.assertEqual(out["quality"], "warming")
        self.assertIsNone(out["hr_bpm"])
        self.assertLess(out["buffer_s"], 0.2)
        self.assertEqual(est.discontinuities, 1)

    def test_missing_face_never_reports_stale_face_flag(self):
        est = RealTimePOSEstimator()
        out = est.update(1.0, {"face_found": False, "rgb": None})
        self.assertFalse(out["face_found"])
        self.assertIsNone(out["hr_bpm"])

    def test_lock_bridges_brief_dip_but_drops_on_sustained_noise(self):
        fs = 15.0
        rng = np.random.default_rng(7)
        est = RealTimePOSEstimator()
        # 1) Acquire clean 72 bpm pulse
        t = 0.0
        out = None
        for k in range(int(14 * fs)):
            t = k / fs
            p = np.sin(2 * np.pi * 1.2 * t)
            rgb = 130.0 + p * np.array([0.9, 1.9, 1.1]) + rng.normal(0, 0.15, 3)
            out = est.update(t, {"face_found": True, "rgb": list(rgb), "motion": 0.2, "skin_ratio": 0.9})
        self.assertIsNotNone(out["hr_bpm"], "Expected clean pulse to acquire lock")
        self.assertLess(abs(out["hr_bpm"] - 72.0), 5.0)

        # 2) Brief ~1.2 s weak-signal dip: should mostly hold instead of immediately flashing '--'
        held_count = 0
        dip_frames = int(1.2 * fs)
        for k in range(dip_frames):
            t += 1.0 / fs
            rgb = rng.normal(130.0, 1.5, 3)
            out = est.update(t, {"face_found": True, "rgb": list(rgb), "motion": 0.4, "skin_ratio": 0.9})
            if out["hr_bpm"] is not None:
                held_count += 1
        self.assertGreaterEqual(held_count / dip_frames, 0.8, "Lock did not bridge a 1.2 s brief dip")

        # 3) Sustained pure noise: because a 12 s sliding window still contains ~8 s of clean
        #    pulse right after noise starts, plus hold-budget time, full drop takes ~20 s.
        #    Feed 30 s and require lock to drop into '--' well before the end, and that the
        #    final 5 s of pure noise end with withheld readings (no persistent noise lock).
        last_five_seconds_withheld = 0
        total_noise_frames = int(30 * fs)
        tail_start = total_noise_frames - int(5 * fs)
        first_withheld_idx = None
        for k in range(total_noise_frames):
            t += 1.0 / fs
            rgb = rng.normal(130.0, 2.0, 3)
            out = est.update(t, {"face_found": True, "rgb": list(rgb), "motion": 0.4, "skin_ratio": 0.9})
            withheld = out["quality"] == "poor" and out["hr_bpm"] is None
            if withheld and first_withheld_idx is None:
                first_withheld_idx = k
            if k >= tail_start and withheld:
                last_five_seconds_withheld += 1
        self.assertIsNotNone(first_withheld_idx, "Monitor never dropped lock during sustained noise")
        self.assertLess(first_withheld_idx, total_noise_frames - int(5 * fs), "Lock dropped too late")
        self.assertGreater(last_five_seconds_withheld, 0.9 * int(5 * fs), "Final 5 s of pure noise should be withheld")


class TestTrackerGeometry(unittest.TestCase):
    def test_rois_inside_face_box(self):
        tracker = FaceSkinTracker()
        fixed_box = [120.0, 60.0, 200.0, 200.0]
        tracker._detect_face = lambda gray, w, h: (fixed_box, None)
        bgr = np.full((480, 640, 3), (150, 170, 190), dtype=np.uint8)
        r = tracker.process(bgr, 0.0)
        self.assertTrue(r["face_found"])
        self.assertEqual(len(r["rois"]), 3)
        fb = r["face_box"]
        for roi in r["rois"]:
            self.assertGreaterEqual(roi["x"], fb["x"])
            self.assertGreaterEqual(roi["y"], fb["y"])
            self.assertLessEqual(roi["x"] + roi["w"], fb["x"] + fb["w"])
            self.assertLessEqual(roi["y"] + roi["h"], fb["y"] + fb["h"])
        forehead_cy = r["rois"][0]["y"] + r["rois"][0]["h"] / 2
        cheek_cy = r["rois"][1]["y"] + r["rois"][1]["h"] / 2
        self.assertLess(forehead_cy, cheek_cy)
        self.assertLess(forehead_cy, fb["y"] + 0.3 * fb["h"])


if __name__ == "__main__":
    unittest.main()
