"""Face detection, multi-patch skin ROI tracking and colour extraction for webcam rPPG.

Uses OpenCV's bundled Haar frontal-face cascade (no external model download), EMA box smoothing
with optional re-detection every few frames, three anatomical skin patches (forehead and left/right
cheekbones below eyeglass rims) and a YCrCb skin-colour gate to reject hair, brows and frame edges.
"""
import math

import cv2
import numpy as np


class FaceSkinTracker:
    def __init__(self, detect_every_n=4, ema_alpha=0.35, max_hold_s=0.6):
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.cascade = cv2.CascadeClassifier(cascade_path)
        if self.cascade.empty():
            raise RuntimeError(f"Failed to load Haar cascade: {cascade_path}")
        self.detect_every_n = int(detect_every_n)
        self.ema_alpha = float(ema_alpha)
        self.max_hold_s = float(max_hold_s)
        self.frame_idx = 0
        self.box = None  # [x, y, w, h] float in full-res frame coords
        self.last_face_time = -1e9
        self.prev_gray_small = None

    @staticmethod
    def _iou(a, b):
        ax1, ay1, ax2, ay2 = a[0], a[1], a[0] + a[2], a[1] + a[3]
        bx1, by1, bx2, by2 = b[0], b[1], b[0] + b[2], b[1] + b[3]
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        inter = iw * ih
        union = a[2] * a[3] + b[2] * b[3] - inter
        return inter / union if union > 0 else 0.0

    def _detect_face(self, gray_full, w, h):
        scale = min(1.0, 320.0 / max(1, w))
        small = cv2.resize(gray_full, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        faces = self.cascade.detectMultiScale(small, scaleFactor=1.1, minNeighbors=6, minSize=(40, 40))
        if len(faces) == 0:
            return None, small
        cand = []
        for (fx, fy, fw, fh) in faces:
            full_box = [fx / scale, fy / scale, fw / scale, fh / scale]
            cand.append(full_box)
        if self.box is not None:
            # Prefer box that overlaps current tracked face; tie-break by area
            cand.sort(key=lambda b: (self._iou(b, self.box), b[2] * b[3]), reverse=True)
        else:
            cand.sort(key=lambda b: b[2] * b[3], reverse=True)
        return cand[0], small

    def reset(self):
        self.box = None
        self.last_face_time = -1e9
        self.frame_idx = 0
        self.prev_gray_small = None

    def process(self, bgr, t_now):
        """Process a BGR frame at timestamp t_now (seconds). Returns dict with face/ROIs/RGB/motion."""
        self.frame_idx += 1
        h, w = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        # Motion proxy on central face area from previous frame
        motion = 0.0
        small_gray = cv2.resize(gray, (160, 120), interpolation=cv2.INTER_AREA)
        if self.prev_gray_small is not None:
            motion = float(np.mean(np.abs(small_gray.astype(np.float32) - self.prev_gray_small.astype(np.float32))))
        self.prev_gray_small = small_gray

        run_detect = (self.box is None) or (self.frame_idx % self.detect_every_n == 0) or (t_now - self.last_face_time > 0.25)
        detected = False
        if run_detect:
            det, _ = self._detect_face(gray, w, h)
            if det is not None:
                detected = True
                self.last_face_time = t_now
                if self.box is None:
                    self.box = [float(v) for v in det]
                else:
                    a = self.ema_alpha
                    self.box = [self.ema_alpha * d + (1 - a) * b for d, b in zip(det, self.box)]

        # Freshness check: if face lost too long, drop tracking
        fresh = self.box is not None and (t_now - self.last_face_time) <= self.max_hold_s
        if not fresh:
            self.box = None
            return {
                "face_found": False,
                "face_box": None,
                "rois": [],
                "rgb": None,
                "skin_ratio": 0.0,
                "motion": round(motion, 2),
                "mean_green": 0.0,
            }

        fx, fy, fw, fh = self.box
        # Anatomical skin patches (relative to Haar face box)
        # Forehead avoids hairline top and eyebrows/glasses (~0.35-0.5 fh)
        # Cheeks sit below eyeglass lenses (~0.58-0.70 fh)
        patches_rel = [
            ("forehead", 0.50, 0.17, 0.32, 0.09),
            ("cheek_l", 0.27, 0.63, 0.18, 0.13),
            ("cheek_r", 0.73, 0.63, 0.18, 0.13),
        ]
        roi_rects = []
        all_rgb_pixels = []
        ratios = []

        ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        cr_ch = ycrcb[:, :, 1]
        cb_ch = ycrcb[:, :, 2]

        for name, cxr, cyr, wr, hr in patches_rel:
            cx, cy = fx + cxr * fw, fy + cyr * fh
            pw, ph = max(4.0, wr * fw), max(4.0, hr * fh)
            x0 = int(max(0, round(cx - pw / 2)))
            y0 = int(max(0, round(cy - ph / 2)))
            x1 = int(min(w, round(cx + pw / 2)))
            y1 = int(min(h, round(cy + ph / 2)))
            if x1 - x0 < 3 or y1 - y0 < 3:
                continue
            roi_rects.append({"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0, "name": name})
            patch_bgr = bgr[y0:y1, x0:x1].reshape(-1, 3)
            cr = cr_ch[y0:y1, x0:x1].reshape(-1)
            cb = cb_ch[y0:y1, x0:x1].reshape(-1)
            skin_mask = (cr >= 133) & (cr <= 178) & (cb >= 77) & (cb <= 127)
            ratio = float(np.mean(skin_mask))
            ratios.append(ratio)
            if np.sum(skin_mask) >= max(6, int(0.15 * len(skin_mask))):
                all_rgb_pixels.append(patch_bgr[skin_mask].mean(axis=0)[::-1])  # BGR -> RGB
            else:
                # Fallback to median patch colour if strict skin mask fails under unusual lighting
                all_rgb_pixels.append(np.median(patch_bgr, axis=0)[::-1])

        if not all_rgb_pixels:
            return {
                "face_found": False, "face_box": None, "rois": [], "rgb": None,
                "skin_ratio": 0.0, "motion": round(motion, 2), "mean_green": 0.0,
            }

        rgb = np.mean(np.array(all_rgb_pixels), axis=0)
        mean_green = float(rgb[1])
        return {
            "face_found": True,
            "face_box": {"x": int(round(fx)), "y": int(round(fy)), "w": int(round(fw)), "h": int(round(fh))},
            "rois": roi_rects,
            "rgb": [round(float(v), 3) for v in rgb],
            "skin_ratio": round(float(np.mean(ratios)), 3) if ratios else 0.0,
            "motion": round(motion, 2),
            "mean_green": round(mean_green, 2),
        }
