"""Face detection, stabilized fixed-pixel skin mask and colour extraction for webcam rPPG.

Uses OpenCV's bundled Haar frontal-face cascade (no external model download). Haar boxes quantize
width in ~10% steps (scaleFactor=1.1); abrupt box or skin-mask changes shift spatial averages by
whole grey levels and inject broadband step transients. Therefore:
- Bounding-box position and size are smoothed separately (heavy damping on width/height), and
  an internal anchor box follows with slow EMA.
- The YCrCb skin-pixel index set inside the anchor face interior is computed ONCE per stable
  anchor and reused unchanged frame after frame (fixed spatial pixel set). It is recomputed only
  if the detected face moves far from the anchor centre (>35 px) or on reset.
"""
import cv2
import numpy as np

# Interior face skin window (covers forehead + cheeks, avoids outer contour/jaw outline).
SKIN_WINDOW_REL = (0.50, 0.47, 0.64, 0.75)

DISPLAY_PATCHES_REL = [
    ("forehead", 0.50, 0.16, 0.34, 0.10),
    ("cheek_l", 0.32, 0.65, 0.18, 0.12),
    ("cheek_r", 0.68, 0.65, 0.18, 0.12),
]


class FaceSkinTracker:
    def __init__(self, detect_every_n=4, ema_alpha=0.35, max_hold_s=0.6, size_ema_alpha=0.05):
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.cascade = cv2.CascadeClassifier(cascade_path)
        if self.cascade.empty():
            raise RuntimeError(f"Failed to load Haar cascade: {cascade_path}")
        self.detect_every_n = int(detect_every_n)
        self.ema_alpha = float(ema_alpha)
        self.size_ema_alpha = float(size_ema_alpha)
        self.max_hold_s = float(max_hold_s)
        self.frame_idx = 0
        self.box = None  # [x, y, w, h] float in full-res frame coords
        self.last_face_time = -1e9
        self.prev_gray_small = None
        self.anchor = None  # [cx, cy, w, h] slow anchor for fixed pixel mask
        self.mask_rect = None  # (x0, y0, x1, y1)
        self.mask_flat_idx = None  # flat pixel indices (0..H*W-1 within rect) of fixed skin pixels
        self.mask_area_ratio = 0.0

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
        cand = [[fx / scale, fy / scale, fw / scale, fh / scale] for (fx, fy, fw, fh) in faces]
        if self.box is not None:
            cand.sort(key=lambda b: (self._iou(b, self.box), b[2] * b[3]), reverse=True)
        else:
            cand.sort(key=lambda b: b[2] * b[3], reverse=True)
        return cand[0], small

    def reset(self):
        self.box = None
        self.last_face_time = -1e9
        self.frame_idx = 0
        self.prev_gray_small = None
        self.anchor = None
        self.mask_rect = None
        self.mask_flat_idx = None
        self.mask_area_ratio = 0.0

    def _rebuild_mask(self, bgr, w, h):
        cx, cy, aw, ah = self.anchor
        fx, fy = cx - aw * 0.5, cy - ah * 0.5
        cxr, cyr, wr, hr = SKIN_WINDOW_REL
        rx0, ry0 = fx + cxr * aw, fy + cyr * ah
        x0 = int(max(0, round(rx0 - wr * aw * 0.5)))
        x1 = int(min(w, round(rx0 + wr * aw * 0.5)))
        y0 = int(max(0, round(ry0 - hr * ah * 0.5)))
        y1 = int(min(h, round(ry0 + hr * ah * 0.5)))
        self.mask_rect = (x0, y0, x1, y1)
        if x1 - x0 < 6 or y1 - y0 < 6:
            self.mask_flat_idx = None
            self.mask_area_ratio = 0.0
            return
        ycrcb = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2YCrCb)
        cr, cb = ycrcb[:, :, 1].reshape(-1), ycrcb[:, :, 2].reshape(-1)
        sm = (cr >= 133) & (cr <= 178) & (cb >= 77) & (cb <= 127)
        self.mask_area_ratio = float(np.mean(sm))
        if np.sum(sm) >= 30:
            self.mask_flat_idx = np.where(sm)[0]
        else:
            # Too dark/occluded for YCrCb gate: use all pixels inside inner window (never churn subset)
            self.mask_flat_idx = np.arange((x1 - x0) * (y1 - y0))
            self.mask_area_ratio = 0.0

    def process(self, bgr, t_now):
        """Process a BGR frame at timestamp t_now (seconds). Returns dict with face/ROIs/RGB/motion."""
        self.frame_idx += 1
        h, w = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        motion = 0.0
        small_gray = cv2.resize(gray, (160, 120), interpolation=cv2.INTER_AREA)
        if self.prev_gray_small is not None:
            motion = float(np.mean(np.abs(small_gray.astype(np.float32) - self.prev_gray_small.astype(np.float32))))
        self.prev_gray_small = small_gray

        run_detect = (self.box is None) or (self.frame_idx % self.detect_every_n == 0) or (t_now - self.last_face_time > 0.25)
        if run_detect:
            det, _ = self._detect_face(gray, w, h)
            if det is not None:
                self.last_face_time = t_now
                if self.box is None:
                    self.box = [float(v) for v in det]
                else:
                    a, sa = self.ema_alpha, self.size_ema_alpha
                    self.box = [
                        a * det[0] + (1.0 - a) * self.box[0],
                        a * det[1] + (1.0 - a) * self.box[1],
                        sa * det[2] + (1.0 - sa) * self.box[2],
                        sa * det[3] + (1.0 - sa) * self.box[3],
                    ]

        fresh = self.box is not None and (t_now - self.last_face_time) <= self.max_hold_s
        if not fresh:
            self.reset()
            return {
                "face_found": False, "face_box": None, "rois": [], "rgb": None,
                "skin_ratio": 0.0, "motion": round(motion, 2), "mean_green": 0.0,
            }

        fx, fy, fw, fh = self.box
        cx_now, cy_now = fx + fw * 0.5, fy + fh * 0.5
        rebuild = False
        if self.anchor is None:
            self.anchor = [cx_now, cy_now, fw, fh]
            rebuild = True
        else:
            self.anchor[0] += 0.06 * (cx_now - self.anchor[0])
            self.anchor[1] += 0.06 * (cy_now - self.anchor[1])
            self.anchor[2] += 0.01 * (fw - self.anchor[2])
            self.anchor[3] += 0.01 * (fh - self.anchor[3])
            if np.hypot(cx_now - self.anchor[0], cy_now - self.anchor[1]) > 35.0:
                self.anchor = [cx_now, cy_now, fw, fh]
                rebuild = True

        if rebuild or self.mask_flat_idx is None or self.mask_rect is None:
            self._rebuild_mask(bgr, w, h)

        x0, y0, x1, y1 = self.mask_rect
        patch_bgr = bgr[y0:y1, x0:x1]
        flat = patch_bgr.reshape(-1, 3)
        idx = self.mask_flat_idx if self.mask_flat_idx is not None and self.mask_flat_idx.max(initial=0) < len(flat) else np.arange(len(flat))
        sel = flat[idx]
        rgb = [float(sel[:, 2].mean()), float(sel[:, 1].mean()), float(sel[:, 0].mean())]

        # Display patches for overlay / API compatibility
        ax, ay, aw, ah = self.anchor[0] - self.anchor[2] * 0.5, self.anchor[1] - self.anchor[3] * 0.5, self.anchor[2], self.anchor[3]
        roi_rects = []
        for name, cxr, cyr, wr, hr in DISPLAY_PATCHES_REL:
            pcx, pcy = ax + cxr * aw, ay + cyr * ah
            pw, ph = wr * aw, hr * ah
            px0, px1 = int(max(0, round(pcx - pw / 2))), int(min(w, round(pcx + pw / 2)))
            py0, py1 = int(max(0, round(pcy - ph / 2))), int(min(h, round(pcy + ph / 2)))
            roi_rects.append({"x": px0, "y": py0, "w": px1 - px0, "h": py1 - py0, "name": name})

        return {
            "face_found": True,
            "face_box": {"x": int(round(ax)), "y": int(round(ay)), "w": int(round(aw)), "h": int(round(ah))},
            "rois": roi_rects,
            "mask_rect": {"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0},
            "rgb": [round(v, 4) for v in rgb],
            "skin_ratio": round(float(self.mask_area_ratio), 3),
            "motion": round(motion, 2),
            "mean_green": round(rgb[1], 2),
        }
