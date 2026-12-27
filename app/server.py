#!/usr/bin/env python3
"""Local web server for the real-time webcam rPPG monitor.

Uses only Python's standard library HTTP server plus OpenCV / NumPy / SciPy from
rppg_monitor. Frames posted by the browser are decoded in memory, processed by
FaceSkinTracker + RealTimePOSEstimator under a lock, and never written to disk.

Usage:
    python app/server.py                 # serves http://127.0.0.1:8765 and opens browser
    python app/server.py --no-browser --port 8765
    python app/server.py --self-test
"""
import argparse
import json
import os
import sys
import threading
import time
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rppg_monitor.realtime import RealTimePOSEstimator  # noqa: E402
from rppg_monitor.tracker import FaceSkinTracker  # noqa: E402

STATIC_DIR = Path(__file__).resolve().parent / "static"
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".png": "image/png",
    ".svg": "image/svg+xml",
}

MAX_BODY_BYTES = 8 * 1024 * 1024  # 8 MB cap on incoming JPEG frames


class AppState:
    def __init__(self, enable_camera=False, camera_index=0):
        self.lock = threading.Lock()
        self.tracker = FaceSkinTracker(detect_every_n=4, ema_alpha=0.35, max_hold_s=0.6)
        self.estimator = RealTimePOSEstimator(window_s=12.0, min_warmup_s=10.0)
        self.frames_processed = 0
        self.started_at = time.time()
        # Warm OpenCV Haar cascade internals once so the first live frame does not pay ~1.4 s cold start
        self.tracker.process(np.zeros((240, 320, 3), dtype=np.uint8), -10.0)
        self.tracker.reset()
        self.enable_camera = bool(enable_camera)
        self.camera_index = int(camera_index)
        self.cam_running = False
        self.latest_jpeg = None
        self.jpeg_seq = 0
        self.last_state = self.estimator.update(0.0, {"face_found": False, "rgb": None})
        self.last_state["message"] = "Server camera starting..." if self.enable_camera else "POST frames to /api/frame mode"
        self._cam_stop = threading.Event()
        self._cam_thread = None
        if self.enable_camera:
            self.start_camera()

    def start_camera(self):
        if self._cam_thread is not None and self._cam_thread.is_alive():
            return
        self._cam_stop.clear()
        self.cam_running = True
        self._cam_thread = threading.Thread(target=self._camera_loop, daemon=True)
        self._cam_thread.start()

    def stop_camera(self):
        self._cam_stop.set()
        self.cam_running = False
        if self._cam_thread is not None:
            self._cam_thread.join(timeout=3.0)

    def _camera_loop(self):
        cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            with self.lock:
                self.last_state = dict(self.last_state)
                self.last_state["message"] = (
                    f"Server could not open camera index {self.camera_index}. Close other apps using the camera and restart server."
                )
            self.cam_running = False
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FPS, 30)
        try:
            while not self._cam_stop.is_set():
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    time.sleep(0.02)
                    continue
                t_sec = time.perf_counter()
                t0 = time.perf_counter()
                with self.lock:
                    feats = self.tracker.process(bgr, t_sec)
                    st = self.estimator.update(t_sec, feats)
                    self.frames_processed += 1
                    st["face_found"] = bool(feats["face_found"])
                    st["face_box"] = feats["face_box"]
                    st["rois"] = feats["rois"]
                    st["mask_rect"] = feats.get("mask_rect")
                    st["frame_size"] = [int(bgr.shape[1]), int(bgr.shape[0])]
                    st["server_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
                    st["discontinuities"] = self.estimator.discontinuities
                    st["frames_processed"] = self.frames_processed
                    self.last_state = st
                    ok_enc, jpg = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                    if ok_enc:
                        self.latest_jpeg = jpg.tobytes()
                        self.jpeg_seq += 1
        finally:
            cap.release()
            self.cam_running = False

    def get_state(self):
        with self.lock:
            return dict(self.last_state)

    def reset(self):
        with self.lock:
            self.tracker.reset()
            self.estimator.reset()
            self.frames_processed = 0

    def process_jpeg(self, jpeg_bytes, t_sec=None):
        t0 = time.perf_counter()
        bgr = cv2.imdecode(np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Invalid JPEG payload")
        if t_sec is None:
            t_sec = time.perf_counter()  # monotonic clock, matching server camera loop
        t_sec = float(t_sec)
        with self.lock:
            feats = self.tracker.process(bgr, t_sec)
            state = self.estimator.update(t_sec, feats)
            self.frames_processed += 1
            state["face_found"] = bool(feats["face_found"])
            state["face_box"] = feats["face_box"]
            state["rois"] = feats["rois"]
            state["frame_size"] = [int(bgr.shape[1]), int(bgr.shape[0])]
            state["tracker_motion"] = feats["motion"]
            state["frames_processed"] = self.frames_processed
            state["server_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            state["discontinuities"] = self.estimator.discontinuities
            state["last_reset_dt"] = getattr(self.estimator, "last_reset_dt", None)
            return state

    def status(self):
        return {
            "ok": True,
            "service": "rppg-pos-monitor",
            "frames_processed": self.frames_processed,
            "uptime_s": round(time.time() - self.started_at, 1),
        }


def make_handler(state):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True  # TCP_NODELAY: avoid 200ms+ Nagle/delayed-ACK stalls per frame
        wbufsize = 65536  # buffer headers + body into a single socket write

        def log_message(self, fmt, *args):
            # Quiet per-frame request logs; keep server output clean.
            pass

        def _send_json(self, obj, status=200):
            payload = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")  # one connection per frame avoids head-of-line stalls
            self.end_headers()
            self.wfile.write(payload)
            self.wfile.flush()
            self.close_connection = True

        def _serve_static(self, rel_path):
            rel_path = rel_path.lstrip("/") or "index.html"
            target = (STATIC_DIR / rel_path).resolve()
            if not str(target).startswith(str(STATIC_DIR.resolve())) or not target.is_file():
                self.send_error(404, "Not found")
                return
            data = target.read_bytes()
            ctype = CONTENT_TYPES.get(target.suffix.lower(), "application/octet-stream")
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            self.wfile.flush()

        def _serve_mjpeg(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            last_seq = -1
            try:
                while not state._cam_stop.is_set():
                    with state.lock:
                        seq = state.jpeg_seq
                        buf = state.latest_jpeg
                    if buf is not None and seq != last_seq:
                        last_seq = seq
                        hdr = ("--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                               + str(len(buf)) + "\r\n\r\n").encode("ascii")
                        self.wfile.write(hdr + buf + b"\r\n")
                        self.wfile.flush()
                    else:
                        time.sleep(0.04)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                pass
            finally:
                self.close_connection = True

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/api/health":
                self._send_json(state.status())
                return
            if path == "/api/state":
                self._send_json(state.get_state())
                return
            if path == "/stream.mjpg":
                self._serve_mjpeg()
                return
            self._serve_static(path)

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY_BYTES:
                self._send_json({"ok": False, "error": "Payload too large"}, status=413)
                return
            body = self.rfile.read(length) if length > 0 else b""
            try:
                if path == "/api/reset":
                    state.reset()
                    self._send_json({"ok": True})
                    return
                if path == "/api/frame":
                    if getattr(state, "enable_camera", False):
                        # Single owner of estimator clock: never mix browser POST timestamps with server perf_counter loop.
                        self._send_json({
                            "ok": False,
                            "error": "Server-side camera capture is active; read GET /api/state + /stream.mjpg, or start server with --no-camera for browser frame upload.",
                        }, status=409)
                        return
                    t_sec = None
                    hdr = self.headers.get("X-Capture-Time-Ms")
                    if hdr is not None:
                        try:
                            val = float(hdr) / 1000.0
                            if np.isfinite(val) and val > 0:
                                t_sec = val
                        except ValueError:
                            t_sec = None
                    result = state.process_jpeg(body, t_sec)
                    self._send_json(result)
                    return
                self._send_json({"ok": False, "error": "Unknown endpoint"}, status=404)
            except ValueError as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=400)
            except Exception as exc:  # keep server alive on unexpected frame errors
                self._send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status=500)

    return Handler


class Server(ThreadingHTTPServer):
    # On Windows, SO_REUSEADDR (allow_reuse_address=True) lets a SECOND process bind the same
    # active listening port and split requests between instances. Never allow that here.
    allow_reuse_address = (os.name != "nt")
    daemon_threads = True
    request_queue_size = 64  # avoid SYN backlog drops under concurrent frame POSTs


def run_server(host="127.0.0.1", port=8765, open_browser=False, camera=True, camera_index=0):
    state = AppState(enable_camera=camera, camera_index=camera_index)
    try:
        server = Server((host, port), make_handler(state))
    except Exception:
        state.stop_camera()
        raise
    url = f"http://{host}:{server.server_address[1]}/"
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        state.stop_camera()
        server.shutdown()
        server.server_close()


def self_test():
    state = AppState()
    server = Server(("127.0.0.1", 0), make_handler(state))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(base + "/api/health", timeout=5) as resp:
            health = json.loads(resp.read().decode("utf-8"))
        assert health["ok"] is True

        with urllib.request.urlopen(base + "/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
        assert "rPPG" in html

        # Post synthetic frames without a face; pipeline must respond cleanly and withhold HR.
        img = np.full((240, 320, 3), 90, dtype=np.uint8)
        ok, jpg = cv2.imencode(".jpg", img)
        assert ok
        req = urllib.request.Request(
            base + "/api/frame",
            data=jpg.tobytes(),
            headers={"Content-Type": "image/jpeg", "X-Capture-Time-Ms": "1000"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            out = json.loads(resp.read().decode("utf-8"))
        for key in ("hr_bpm", "quality", "message", "face_found", "rois", "face_box"):
            assert key in out, f"missing key {key}"
        assert out["hr_bpm"] is None

        # Reset endpoint clears processed frame count
        req_reset = urllib.request.Request(base + "/api/reset", data=b"", method="POST")
        with urllib.request.urlopen(req_reset, timeout=5) as resp:
            assert json.loads(resp.read().decode("utf-8"))["ok"] is True
        assert state.status()["frames_processed"] == 0

        print("SELF-TEST PASSED: /api/health, static index, /api/frame decode + gating, /api/reset all OK")
    finally:
        server.shutdown()
        server.server_close()


def main():
    ap = argparse.ArgumentParser(description="Real-time webcam rPPG monitor server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true", help="Do not auto-open default browser")
    ap.add_argument("--no-camera", action="store_true", help="Do not open local camera on server (POST-frame mode only)")
    ap.add_argument("--camera-index", type=int, default=0, help="OpenCV camera index for server capture (default 0)")
    ap.add_argument("--self-test", action="store_true", help="Run HTTP API smoke test and exit")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    print(f"Starting rPPG monitor at http://{args.host}:{args.port}/ (Ctrl+C to stop)")
    try:
        run_server(args.host, args.port, open_browser=not args.no_browser, camera=not args.no_camera, camera_index=args.camera_index)
    except OSError as exc:
        print(f"ERROR: Cannot listen on {args.host}:{args.port} ({exc}). Another server instance is likely already running on this port. Close it first or pass a different --port.")
        sys.exit(2)


if __name__ == "__main__":
    main()
