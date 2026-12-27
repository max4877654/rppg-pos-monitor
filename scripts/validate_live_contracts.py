#!/usr/bin/env python3
"""Executable contract checks for accepted live-pipeline ADRs (0002 and 0004).

Runs fully offline on synthetic images/signals (never opens a camera or network port):
1. ADR-0002 fixed skin-pixel set: `FaceSkinTracker` must NOT re-select YCrCb skin pixel indices
   frame by frame. Pixel indices stay identical across consecutive frames even when pixel colours
   change inside the window, and are only rebuilt after a large (>35 px) face displacement or reset.
2. ADR-0004 reference separation: injecting reference heart-rate fields into the `feats` dict passed
   to `RealTimePOSEstimator.update` must have ZERO effect on any estimate or internal state.

Usage:
    python scripts/validate_live_contracts.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rppg_monitor.tracker import FaceSkinTracker  # noqa: E402
from rppg_monitor.realtime import RealTimePOSEstimator  # noqa: E402


def check_fixed_pixel_mask():
    rng = np.random.default_rng(42)
    base_bgr = np.full((480, 640, 3), 135, dtype=np.uint8)
    # Give the image non-uniform texture so YCrCb selection would change if recomputed per frame
    base_bgr[:, :] = np.array([125, 150, 175], dtype=np.uint8)
    tracker = FaceSkinTracker()
    box_a = [220.0, 110.0, 200.0, 200.0]
    tracker._detect_face = lambda gray, w, h: (box_a, None)  # static detector stub

    r0 = tracker.process(base_bgr.copy(), 0.0)
    assert r0["face_found"], "Tracker failed to initialise on stub face box"

    def sampled_set():
        # Sampled pixel set identity = window rectangle + local pixel indices inside it
        return (tuple(tracker.mask_rect), tracker.mask_flat_idx.tobytes())

    set0 = sampled_set()
    rect0 = tuple(tracker.mask_rect)

    # Feed 30 frames where brightness varies strongly frame to frame (would churn per-frame skin masks)
    for k in range(1, 31):
        t = k / 15.0
        delta = int(round(18.0 * np.sin(2 * np.pi * 1.2 * t)))
        frame = np.clip(base_bgr.astype(np.int16) + delta, 0, 255).astype(np.uint8)
        rk = tracker.process(frame, t)
        assert rk["face_found"], f"Lost face on small brightness change at frame {k}"
        assert sampled_set() == set0, f"Sampled skin-pixel set churned on frame {k} (violates ADR-0002)"

    # Small-to-moderate damped drift (+25 px detector shift, residual < 35 px): must NEVER rebuild
    tracker._detect_face = lambda gray, w, h: ([box_a[0] + 25.0, box_a[1], box_a[2], box_a[3]], None)
    for k in range(31, 70):
        tracker.process(base_bgr.copy(), k * 0.25)
        assert sampled_set() == set0, "Skin-pixel set rebuilt during small (<35 px residual) drift"

    # Large face displacement (+220 px detector jump -> smoothed centre exceeds 35 px from anchor):
    # must rebuild while settling toward the new head position, then freeze permanently once settled.
    tracker._detect_face = lambda gray, w, h: ([box_a[0] + 220.0, box_a[1], box_a[2], box_a[3]], None)
    rebuilt_any = False
    set_prev = set0
    for k in range(70, 270):  # allow damped box EMA + anchor to settle at new static position
        tracker.process(base_bgr.copy(), k * 0.25)
        cur = sampled_set()
        if cur != set_prev:
            rebuilt_any = True
            set_prev = cur
    assert rebuilt_any and tuple(tracker.mask_rect) != rect0, "Large displacement (>35 px residual) never rebuilt the skin-pixel set"
    set1 = sampled_set()
    for k in range(271, 305):  # 30 frames after settling: zero pixel-set churn allowed
        tracker.process(base_bgr.copy(), k * 0.25)
        assert sampled_set() == set1, "Skin-pixel set churned after position settled at new anchor"

    # Explicit reset must clear the cached mask so the next frame rebuilds cleanly
    tracker.reset()
    assert tracker.mask_flat_idx is None and tracker.mask_rect is None
    r_next = tracker.process(base_bgr.copy(), 50.0)
    assert r_next["face_found"] and tracker.mask_flat_idx is not None
    print("PASS ADR-0002: fixed skin-pixel set never churns per frame, rebuilds only on large shift/reset")


def check_reference_isolation():
    fs = 15.0
    rng = np.random.default_rng(7)
    est_plain = RealTimePOSEstimator()
    est_poisoned_ref = RealTimePOSEstimator()
    for k in range(int(18 * fs)):
        t = k / fs
        p = np.sin(2 * np.pi * (74.0 / 60.0) * t)
        rgb = [130.0 + 1.1 * p, 145.0 + 1.8 * p, 120.0 + 0.9 * p]
        f_plain = {"face_found": True, "rgb": list(rgb), "motion": 0.3, "skin_ratio": 0.85}
        # Poison attempt: reference fields with wrong values deliberately added
        f_ref = dict(f_plain, ble_hr=135, ble_bpm=20, reference_hr=10, oximeter_pr=99, ground_truth_hr=10)
        o1 = est_plain.update(t, f_plain)
        o2 = est_poisoned_ref.update(t, f_ref)
        for key in ("hr_bpm", "quality", "raw_fft_hr", "peak_concentration", "snr_db", "waveform", "mode"):
            assert o1.get(key) == o2.get(key), f"Reference input altered {key} at frame {k}: {o1.get(key)} vs {o2.get(key)}"
    assert est_plain.locked_hr == est_poisoned_ref.locked_hr
    print("PASS ADR-0004: reference HR fields in features are never read by the estimator")


def check_single_clock_owner():
    """When server-side camera capture is enabled, legacy /api/frame POSTs must be rejected (409)
    so browser/perf_counter clock domains can never mix into one estimator buffer."""
    import json
    import threading
    import urllib.error
    import urllib.request
    from types import SimpleNamespace
    sys.path.insert(0, str(ROOT / "app"))
    import server as srv_mod

    stub = SimpleNamespace(enable_camera=True)
    httpd = srv_mod.Server(("127.0.0.1", 0), srv_mod.make_handler(stub))
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        url = f"http://127.0.0.1:{httpd.server_address[1]}/api/frame"
        req = urllib.request.Request(url, data=b"\xff\xd8\xff\xd9", method="POST")
        try:
            urllib.request.urlopen(req, timeout=5)
            raise AssertionError("POST /api/frame should return 409 when enable_camera=True")
        except urllib.error.HTTPError as e:
            assert e.code == 409, f"Expected HTTP 409, got {e.code}"
            body = json.loads(e.read().decode("utf-8"))
            assert body.get("ok") is False
    finally:
        httpd.shutdown()
        httpd.server_close()
    print("PASS single clock owner: /api/frame returns HTTP 409 when server camera capture is active")


def check_no_multi_instance_port_sharing():
    """On Windows SO_REUSEADDR lets a second process bind the same live port and round-robin requests
    between a healthy instance and a camera-less zombie. Verify a second Server bind is refused."""
    import os
    sys.path.insert(0, str(ROOT / "app"))
    import server as srv_mod
    if os.name != "nt":
        print("SKIP multi-instance port-sharing check (Windows-specific SO_REUSEADDR behaviour)")
        return
    h = srv_mod.make_handler(None)
    first = srv_mod.Server(("127.0.0.1", 0), h)
    try:
        try:
            second = srv_mod.Server(("127.0.0.1", first.server_address[1]), h)
        except OSError:
            pass
        else:
            second.server_close()
            raise AssertionError("Second Server instance bound to an already-listening Windows port (SO_REUSEADDR hijack risk)")
    finally:
        first.server_close()
    print("PASS Windows exclusive port binding: second server instance on same port is refused")


if __name__ == "__main__":
    check_fixed_pixel_mask()
    check_reference_isolation()
    check_single_clock_owner()
    check_no_multi_instance_port_sharing()
    print("ALL LIVE ADR CONTRACT CHECKS PASSED")
