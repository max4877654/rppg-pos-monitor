#!/usr/bin/env python3
"""Offline face-video POS demo with synchronized oximeter reference.

Runs POS on UNCOMPRESSED RGB frames (every 2nd frame of the 29.264 fps source,
so signal rate = 14.632 Hz; static Haar box from frame 0 scaled by 1.5), then
renders an annotated visualization MP4. All processing is offline and uses
zero-phase filtfilt (non-causal). Window HR and plotted spectrum share the
exact same filtered segment. Reference card shows 10 s window-mean PR so that
the displayed absolute difference matches the reported window MAE formula.
"""
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import get_data_path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import signal

from run_osf_pos import pos_from_rgb, filter_hr_band, fft_hr_from_filtered, detrend

FFMPEG_DEFAULT = "ffmpeg"  # expects ffmpeg on PATH, or pass --ffmpeg C:/path/to/ffmpeg.exe


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    p = Path(get_data_path()) / "fonts" / "ttf" / name
    return ImageFont.truetype(str(p), size)


def sha256_file(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(str(p), "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def mean_pr_in_span(t, hr_t, a, b):
    grid = np.linspace(max(a, t[0]), min(b, t[-1]), 401)
    vals = np.interp(grid, t, hr_t)
    return float(np.trapz(vals, grid) / (grid[-1] - grid[0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="data/UBFC-rPPG/subject1/slice20s_data.npz", help="UBFC uncompressed RGB frame slice npz")
    ap.add_argument("--gt", default="data/UBFC-rPPG/subject1/ground_truth.txt", help="UBFC ground_truth.txt path")
    ap.add_argument("--out-dir", default="demo_outputs", help="Directory for rendered demo MP4 and metrics JSON")
    ap.add_argument("--stride", type=int, default=2, help="npz stores every 2nd frame of the original 29.264 fps video")
    ap.add_argument("--window-sec", type=float, default=10.0)
    ap.add_argument("--ffmpeg", default=FFMPEG_DEFAULT)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    z = np.load(args.npz)
    frames_rgb = z["frames"]
    orig_fps = float(z["fps"])
    n_sig = frames_rgb.shape[0]
    fs = orig_fps / args.stride
    t_sig = (np.arange(n_sig) * args.stride) / orig_fps

    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    gray0 = cv2.cvtColor(frames_rgb[0], cv2.COLOR_RGB2GRAY)
    dets = cascade.detectMultiScale(gray0, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
    if len(dets) == 0:
        raise RuntimeError("No face detected in first frame")
    fx, fy, fw, fh = [int(v) for v in max(dets, key=lambda b: b[2] * b[3])]
    coef = 1.5
    cx, cy = fx + fw / 2.0, fy + fh / 2.0
    nw, nh = fw * coef, fh * coef
    H, W = frames_rgb.shape[1:3]
    x0 = max(0, int(round(cx - nw / 2)))
    y0 = max(0, int(round(cy - nh / 2)))
    x1 = min(W, int(round(cx + nw / 2)))
    y1 = min(H, int(round(cy + nh / 2)))

    t0 = time.time()
    rgb_trace = np.array([frames_rgb[i, y0:y1, x0:x1].mean(axis=(0, 1)) for i in range(n_sig)], dtype=float)
    bvp = pos_from_rgb(rgb_trace, fs)
    b, a = signal.butter(1, [0.75 / fs * 2, 3.0 / fs * 2], btype="bandpass")

    gt_arr = np.loadtxt(args.gt)
    gt_bvp_raw, gt_hr_raw, t_gt = gt_arr[0], gt_arr[1], gt_arr[2]
    ref_bvp_interp = np.interp(t_sig, t_gt, gt_bvp_raw)
    ref_bvp = signal.filtfilt(b, a, detrend(ref_bvp_interp, 100))
    ref_hr_t = np.interp(t_sig, t_gt, gt_hr_raw)  # t_sig (0..20.43 s) lies strictly inside t_gt (0..52.69 s)

    win_hr = np.full(n_sig, np.nan)
    ref_win_hr = np.full(n_sig, np.nan)
    win_freqs = np.linspace(0.5, 3.3, 400)
    win_specs = np.zeros((n_sig, len(win_freqs)))
    win_frames = int(round(args.window_sec * fs))
    nfft_used = 2 ** (win_frames - 1).bit_length()
    bin_step_bpm = 60.0 * fs / nfft_used
    # Fixed integer-sample windows so card readiness and ref_win_hr share one exact mask
    for i in range(n_sig):
        if i + 1 >= win_frames:
            seg = bvp[i - win_frames + 1:i + 1]
            t_lo, t_hi = t_sig[i - win_frames + 1], t_sig[i]
            y = filter_hr_band(seg, fs)
            win_hr[i] = fft_hr_from_filtered(y, fs)
            ref_win_hr[i] = mean_pr_in_span(t_sig, ref_hr_t, t_lo, t_hi)
            f, p = signal.periodogram(y, fs=fs, nfft=nfft_used, detrend=False)
            sel = (f >= 0.5) & (f <= 3.3)
            win_specs[i] = np.interp(win_freqs, f[sel], p[sel] / (np.max(p[sel]) + 1e-12))
    assert np.array_equal(np.isnan(win_hr), np.isnan(ref_win_hr)), "win_hr and ref_win_hr NaN masks differ"

    # Exact integer-index window evaluation: end targets 11..20 s -> sample indices round(t*fs)
    eval_end_targets = list(range(11, 21))
    eval_idx = np.array([int(round(tt * fs)) for tt in eval_end_targets], dtype=int)
    assert np.all(eval_idx < n_sig) and np.all(~np.isnan(win_hr[eval_idx]))
    actual_end_times = t_sig[eval_idx]
    steps = np.diff(actual_end_times)
    preds_w = win_hr[eval_idx]
    refs_w = ref_win_hr[eval_idx]
    c_local = float(np.mean(refs_w))
    errs_w = preds_w - refs_w
    mae_w = float(np.mean(np.abs(errs_w)))
    rmse_w = float(np.sqrt(np.mean(errs_w ** 2)))
    r_w = float(np.corrcoef(preds_w, refs_w)[0, 1])
    const_mae_w = float(np.mean(np.abs(refs_w - c_local)))
    const_rmse_w = float(np.sqrt(np.mean((refs_w - c_local) ** 2)))

    # Two strictly disjoint equal-length non-overlapping windows [0, win_frames) and [win_frames, 2*win_frames)
    seg_w1 = bvp[0:win_frames]
    seg_w2 = bvp[win_frames:2 * win_frames]
    nonov_pred = np.array([fft_hr_from_filtered(filter_hr_band(seg_w1, fs), fs),
                          fft_hr_from_filtered(filter_hr_band(seg_w2, fs), fs)])
    nonov_ref = np.array([mean_pr_in_span(t_sig, ref_hr_t, t_sig[0], t_sig[win_frames - 1]),
                         mean_pr_in_span(t_sig, ref_hr_t, t_sig[win_frames], t_sig[2 * win_frames - 1])])
    nonov_c_local = float(np.mean(nonov_ref))
    nonov_const_mae = float(np.mean(np.abs(nonov_ref - nonov_c_local)))
    nonov_mae = float(np.mean(np.abs(nonov_pred - nonov_ref)))

    full_pos_hr = float(fft_hr_from_filtered(filter_hr_band(bvp, fs), fs))
    full_ref_hr = float(np.mean(ref_hr_t))
    full_wave_corr = float(np.corrcoef(bvp, ref_bvp)[0, 1])
    final_bin_val = float(win_hr[-1])
    run_start = n_sig - 1
    while run_start - 1 >= win_frames - 1 and abs(win_hr[run_start - 1] - final_bin_val) < 1e-9:
        run_start -= 1
    final_plateau_sec = float(t_sig[-1] - t_sig[run_start] + 1.0 / fs)
    clip_dur_sig = float(t_sig[-1] + args.stride / orig_fps)
    pos_time_sec = time.time() - t0

    metrics = {
        "source_dataset": "UBFC-rPPG Dataset 2, experiment/subject folder subject1",
        "source_url": "https://drive.google.com/drive/folders/1q6U7jKRBUtr6N2rVs1vwZ2wuUT2VDoRy",
        "npz_file": str(args.npz),
        "gt_file": str(args.gt),
        "sha256": {"npz": sha256_file(args.npz), "gt": sha256_file(args.gt)},
        "n_frames_uncompressed_rgb": int(n_sig),
        "original_video_fps": orig_fps,
        "frame_decimation_stride": args.stride,
        "signal_sampling_rate_hz": fs,
        "clip_duration_seconds": clip_dur_sig,
        "face_box_xywh_frame0": [fx, fy, fw, fh],
        "roi_box_xyxy_1p5x_static": [x0, y0, x1, y1],
        "offline_processing_note": "POS and zero-phase filtfilt computed offline on full trace before playback; non-causal and uses static frame-0 ROI.",
        "window_seconds": args.window_sec,
        "fft_nfft_window": int(nfft_used),
        "fft_bin_spacing_bpm": bin_step_bpm,
        "full_clip_pos_hr_bpm": full_pos_hr,
        "full_clip_ref_mean_hr_bpm": full_ref_hr,
        "full_clip_abs_error_bpm": abs(full_pos_hr - full_ref_hr),
        "full_clip_waveform_corr_pos_vs_refppg": full_wave_corr,
        "final_bin_plateau_hr_bpm": final_bin_val,
        "final_bin_plateau_seconds": final_plateau_sec,
        "sliding_window_eval": {
            "nominal_step_seconds": 1.0,
            "actual_end_time_min_s": float(actual_end_times[0]), "actual_end_time_max_s": float(actual_end_times[-1]),
            "actual_step_min_s": float(steps.min()), "actual_step_max_s": float(steps.max()),
            "n_overlapping_windows": int(len(eval_idx)),
            "mae_bpm": mae_w, "rmse_bpm": rmse_w, "pearson_r": r_w,
            "constant_window_mean_mae_bpm": const_mae_w, "constant_window_mean_rmse_bpm": const_rmse_w,
            "constant_window_mean_bpm": c_local,
            "pos_beats_constant_on_this_clip": bool(mae_w < const_mae_w),
            "note": "90%-overlapping windows on one near-stationary clip; constant baseline outperforms POS here. Included for honesty.",
        },
        "nonoverlap_window_eval": {
            "n_windows": 2, "pos_mae_bpm": nonov_mae, "constant_mean_mae_bpm": nonov_const_mae,
            "constant_mean_bpm": nonov_c_local,
            "pos_hrs_bpm": [round(float(x), 2) for x in nonov_pred], "ref_hrs_bpm": [round(float(x), 2) for x in nonov_ref],
        },
        "compute_seconds_for_rgb_to_pos_and_fft": pos_time_sec,
        "pipeline": "Static frame-0 Haar box -> 1.5x enlarged ROI mean RGB -> POS (1.6s, mean-div, stride 1, overlap-add sum, detrend 100, 0.75-3Hz) -> 10s window detrend + 0.6-3.3Hz BP -> periodogram next-pow2 FFT",
    }
    json_path = out_dir / "face_video_pos_metrics.json"
    json_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("Full clip POS/ref/err:", round(full_pos_hr, 2), round(full_ref_hr, 2), round(abs(full_pos_hr - full_ref_hr), 2), "corr:", round(full_wave_corr, 3), flush=True)
    print("Sliding windows POS MAE vs const MAE:", round(mae_w, 2), "vs", round(const_mae_w, 2), flush=True)
    print("Non-overlap 10s windows POS MAE vs const MAE:", round(nonov_mae, 2), "vs", round(nonov_const_mae, 2), flush=True)

    # Summary figure (presentation-friendly large fonts)
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 7.4), dpi=140)
    ax = axes[0, 0]
    ax.plot(t_sig, rgb_trace[:, 0] / rgb_trace[:, 0].mean(), color="#c0392b", lw=1.5, label="R / mean")
    ax.plot(t_sig, rgb_trace[:, 1] / rgb_trace[:, 1].mean(), color="#2b8c44", lw=1.5, label="G / mean")
    ax.plot(t_sig, rgb_trace[:, 2] / rgb_trace[:, 2].mean(), color="#3465a4", lw=1.5, label="B / mean")
    ax.set_title("Uncompressed ROI RGB / mean (static 1.5× box)", fontsize=14)
    ax.set_xlabel("Time (s)", fontsize=12); ax.set_ylabel("Ratio to mean", fontsize=12)
    ax.tick_params(labelsize=11); ax.legend(fontsize=11, loc="upper right")

    ax = axes[0, 1]
    seg = t_sig >= (t_sig[-1] - 6.0)
    bn = (bvp[seg] - np.mean(bvp[seg])) / (np.std(bvp[seg]) + 1e-9)
    rn = (ref_bvp[seg] - np.mean(ref_bvp[seg])) / (np.std(ref_bvp[seg]) + 1e-9)
    ax.plot(t_sig[seg], bn, color="#007A87", lw=2.2, label="POS BVP (z)")
    ax.plot(t_sig[seg], rn, color="#E06C2B", lw=1.6, alpha=0.9, label="Filtered oximeter PPG (z)")
    ax.set_title(f"Pulse waveforms (last 6 s; full-clip r = {full_wave_corr:.2f})", fontsize=14)
    ax.set_xlabel("Time (s)", fontsize=12); ax.set_ylabel("z-score", fontsize=12)
    ax.tick_params(labelsize=11); ax.legend(fontsize=10.5)

    ax = axes[1, 0]
    valid_hr = ~np.isnan(win_hr)
    ax.plot(t_sig[valid_hr], win_hr[valid_hr], color="#007A87", lw=2.5, marker="o", ms=3, label=f"POS 10 s FFT (bin {bin_step_bpm:.2f} bpm)")
    ax.plot(t_sig, ref_hr_t, color="#E06C2B", lw=2.2, ls="--", label="Oximeter PR (interpolated)")
    ax.set_title("Window FFT HR quantizes to discrete bins (plateau expected)", fontsize=13.5)
    ax.set_xlabel("Time (s)", fontsize=12); ax.set_ylabel("HR (bpm)", fontsize=12)
    ax.tick_params(labelsize=11); ax.legend(fontsize=10.5, loc="lower right")

    ax = axes[1, 1]
    ax.scatter(refs_w, preds_w, color="#007A87", s=55, zorder=3, label="Sliding windows")
    ax.scatter(nonov_ref, nonov_pred, color="#007A87", marker="D", s=95, edgecolor="k", zorder=4, label="2 non-overlap windows")
    lo, hi = 93, 111
    ax.plot([lo, hi], [lo, hi], "k--", lw=1.3, label="Identity")
    ax.axhline(c_local, color="#d9822b", ls=":", lw=2, label=f"Const. mean ({c_local:.1f})")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("10 s window mean reference PR (bpm)", fontsize=12); ax.set_ylabel("POS HR (bpm)", fontsize=12)
    ax.set_title(f"Overlap MAE {mae_w:.2f} (const {const_mae_w:.2f})\nNon-overlap MAE {nonov_mae:.2f} (const {nonov_const_mae:.2f}) bpm", fontsize=12.5)
    ax.tick_params(labelsize=11); ax.legend(fontsize=9.5, loc="upper left")
    fig.suptitle("Auxiliary video demo: UBFC-rPPG subject1 (offline POS, uncompressed frames, 14.63 Hz, 20.5 s)", fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig_path = out_dir / "face_video_pos_summary.png"
    fig.savefig(fig_path)
    plt.close(fig)

    # Render annotated video at exact 30 fps
    out_w, out_h = 1280, 720
    out_fps = 30.0
    n_out = int(round(clip_dur_sig * out_fps))
    clip_dur = n_out / out_fps
    out_mp4 = out_dir / "ubfc_subject1_face_pos_demo.mp4"
    cmd = [args.ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{out_w}x{out_h}", "-r", f"{out_fps:.0f}", "-i", "-",
           "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", str(out_mp4)]
    ffmpeg_log_f = open(out_dir / "ffmpeg_face_demo.log", "wb")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=ffmpeg_log_f)

    f_title = font(23, True)
    f_sub = font(15, False)
    f_lbl = font(16, True)
    f_small = font(13, False)
    f_big = font(50, True)

    face_disp_w, face_disp_h = 576, 432
    face_x, face_y = 32, 88
    sx, sy = face_disp_w / float(W), face_disp_h / float(H)
    CYAN = (0, 205, 235)

    for k in range(n_out):
        t_cur = k / out_fps
        i = min(int(round(t_cur * fs)), n_sig - 1)
        canvas = Image.new("RGB", (out_w, out_h), (244, 246, 250))
        draw = ImageDraw.Draw(canvas)

        draw.rectangle([0, 0, out_w, 62], fill=(16, 42, 67))
        draw.text((22, 16), "Face Video to Heart Rate: Offline POS Demo", font=f_title, fill="white")
        draw.text((865, 20), "UBFC-rPPG  |  subject1", font=f_sub, fill=(180, 220, 230))

        draw.rounded_rectangle([20, 74, 620, 548], radius=10, fill="white", outline=(215, 222, 232), width=2)
        frame_bgr = cv2.cvtColor(frames_rgb[i], cv2.COLOR_RGB2BGR)
        disp = cv2.resize(frame_bgr, (face_disp_w, face_disp_h), interpolation=cv2.INTER_LINEAR)
        draw.rectangle([face_x - 2, face_y - 2, face_x + face_disp_w + 1, face_y + face_disp_h + 1], outline=(200, 208, 220))
        canvas.paste(Image.fromarray(cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)), (face_x, face_y))
        draw.rectangle([face_x + int(fx * sx), face_y + int(fy * sy), face_x + int((fx + fw) * sx), face_y + int((fy + fh) * sy)], outline=CYAN, width=2)
        draw.rectangle([face_x + int(x0 * sx), face_y + int(y0 * sy), face_x + int(x1 * sx), face_y + int(y1 * sy)], outline=(0, 175, 60), width=3)
        draw.rectangle([32, 527, 46, 539], fill=(0, 175, 60))
        draw.text((52, 523), "1.5× ROI averaged for RGB", font=f_small, fill=(40, 50, 60))
        draw.rectangle([292, 527, 306, 539], fill=CYAN)
        draw.text((312, 523), "Haar face box (frame 0, static)", font=f_small, fill=(40, 50, 60))

        # Left bottom stage & method card
        draw.rounded_rectangle([20, 558, 620, 674], radius=10, fill="white", outline=(215, 222, 232), width=2)
        draw.text((36, 566), f"Video time: {t_cur:5.2f} s / {clip_dur:.1f} s", font=f_lbl, fill=(16, 42, 67))
        bar_x, bar_y, bar_w = 36, 593, 568
        draw.rounded_rectangle([bar_x, bar_y, bar_x + bar_w, bar_y + 10], radius=5, fill=(226, 232, 240))
        prog = max(0.02, min(1.0, t_cur / clip_dur))
        draw.rounded_rectangle([bar_x, bar_y, bar_x + int(bar_w * prog), bar_y + 10], radius=5, fill=(0, 122, 135))
        draw.text((36, 610), "Offline (non-causal filtfilt) • every 2nd frame = 14.63 Hz", font=f_small, fill=(90, 45, 45))
        stage_txt = f"Filling 10 s window ({min(t_sig[i] + 1/fs, args.window_sec):.1f}/10.0 s)" if np.isnan(win_hr[i]) else f"10 s window FFT; discrete bin step = {bin_step_bpm:.2f} bpm"
        draw.text((36, 632), stage_txt, font=f_small, fill=(70, 90, 110))

        # Metric cards with dynamic bpm placement
        hr_val = win_hr[i]
        draw.rounded_rectangle([634, 74, 956, 240], radius=10, fill=(230, 247, 248), outline=(0, 122, 135), width=2)
        draw.text((652, 86), "POS HR (10 s FFT)", font=f_lbl, fill=(0, 100, 110))
        hr_txt = "--" if np.isnan(hr_val) else f"{hr_val:.1f}"
        draw.text((652, 112), hr_txt, font=f_big, fill=(0, 105, 118) if not np.isnan(hr_val) else (110, 125, 135))
        wtxt = draw.textlength(hr_txt, font=f_big)
        draw.text((652 + wtxt + 14, 144), "bpm", font=font(19, True), fill=(0, 100, 110))
        draw.text((652, 186), "FFT bins spaced 3.43 bpm apart", font=f_small, fill=(60, 100, 105))
        draw.text((652, 209), "Full-clip FFT: 106.3 bpm", font=f_small, fill=(60, 100, 105))

        draw.rounded_rectangle([968, 74, 1260, 240], radius=10, fill=(255, 243, 235), outline=(224, 108, 43), width=2)
        hr_ready = not np.isnan(hr_val)
        draw.text((984, 86), "Ref PR (10 s mean)" if hr_ready else "Ref PR (mean so far)", font=f_lbl, fill=(190, 85, 25))
        ref_w_now = ref_win_hr[i] if hr_ready else float(np.mean(ref_hr_t[t_sig <= t_sig[i]]))
        ref_txt = f"{ref_w_now:.1f}"
        draw.text((984, 112), ref_txt, font=f_big, fill=(205, 90, 30))
        wtxt2 = draw.textlength(ref_txt, font=f_big)
        draw.text((984 + wtxt2 + 12, 144), "bpm", font=font(19, True), fill=(190, 85, 25))
        draw.text((984, 186), "CMS50E oximeter", font=f_small, fill=(140, 65, 30))
        if not np.isnan(hr_val):
            draw.text((984, 209), f"Abs. diff: {abs(hr_val - ref_w_now):.1f} bpm", font=f_small, fill=(140, 65, 30))

        # Waveform card with y-axis ticks and clear labels
        draw.rounded_rectangle([634, 252, 1260, 502], radius=10, fill="white", outline=(215, 222, 232), width=2)
        draw.text((650, 262), "Normalized pulse waveforms (last 8 s)", font=f_lbl, fill=(16, 42, 67))
        draw.line([(1010, 272), (1034, 272)], fill=(0, 122, 135), width=3)
        draw.text((1040, 262), "POS BVP", font=f_small, fill=(0, 122, 135))
        draw.line([(1125, 272), (1149, 272)], fill=(224, 108, 43), width=3)
        draw.text((1155, 262), "Ref PPG", font=f_small, fill=(190, 85, 25))

        px0, py0, pw, ph = 684, 296, 556, 178
        for val in [-2, -1, 0, 1, 2]:
            yy = int(py0 + ph / 2 - val / 3.2 * (ph / 2))
            draw.line([(px0, yy), (px0 + pw, yy)], fill=(210, 220, 228) if val == 0 else (238, 242, 246), width=1)
            draw.text((px0 - 32, yy - 8), f"{val:+d}" if val != 0 else "0", font=font(11), fill=(90, 100, 110))
        draw.text((636, py0 + 70), "z", font=font(12, True), fill=(90, 100, 110))
        draw.text((px0 + 6, py0 + 2), f"{t_lo_str} s window" if (t_lo_str := f"{max(t_sig[0], t_sig[i]-8.0):.1f}–{t_sig[i]:.1f}") else "", font=font(11), fill=(110, 120, 130))

        t_lo = max(t_sig[0], t_sig[i] - 8.0)
        m_vis = (t_sig >= t_lo) & (t_sig <= t_sig[i])
        if np.sum(m_vis) >= 2:
            ts_vis = t_sig[m_vis]
            b_seg, r_seg = bvp[m_vis], ref_bvp[m_vis]
            b_norm = (b_seg - np.mean(b_seg)) / (np.std(b_seg) + 1e-9)
            r_norm = (r_seg - np.mean(r_seg)) / (np.std(r_seg) + 1e-9)
            xs = (px0 + (ts_vis - t_lo) / max(1e-6, (t_sig[i] - t_lo)) * pw).astype(int)
            yb = (py0 + ph / 2 - np.clip(b_norm, -3, 3) / 3.2 * (ph / 2)).astype(int)
            yr = (py0 + ph / 2 - np.clip(r_norm, -3, 3) / 3.2 * (ph / 2)).astype(int)
            draw.line(list(zip(xs.tolist(), yr.tolist())), fill=(224, 108, 43), width=2)
            draw.line(list(zip(xs.tolist(), yb.tolist())), fill=(0, 122, 135), width=3)
        draw.text((px0 + 60, py0 + ph + 6), "z-score (bandpass 0.75–3 Hz)", font=font(11), fill=(100, 110, 120))

        # Spectrum card: computed from EXACT same filtered segment
        draw.rounded_rectangle([634, 514, 1260, 674], radius=10, fill="white", outline=(215, 222, 232), width=2)
        draw.text((650, 522), "Window spectrum (same 0.6–3.3 Hz filtered signal)", font=f_lbl, fill=(16, 42, 67))
        sx0, sy0, sw, sh = 690, 554, 538, 90
        for frac in [0.0, 0.5, 1.0]:
            yy = int(sy0 + sh - frac * sh)
            draw.line([(sx0, yy), (sx0 + sw, yy)], fill=(235, 240, 245), width=1)
            draw.text((sx0 - 32, yy - 7), f"{frac:.1f}", font=font(10), fill=(100, 110, 120))
        draw.line([(sx0, sy0), (sx0, sy0 + sh), (sx0 + sw, sy0 + sh)], fill=(180, 190, 200), width=1)
        for bpm_tick in [60, 90, 120, 150, 180]:
            tx = int(sx0 + (bpm_tick - 36.0) / (198.0 - 36.0) * sw)
            draw.line([(tx, sy0 + sh), (tx, sy0 + sh + 4)], fill=(150, 160, 170))
            draw.text((tx - 12, sy0 + sh + 5), str(bpm_tick), font=font(10), fill=(110, 120, 130))
        if not np.isnan(hr_val):
            sp = win_specs[i]
            pts = []
            for jf, fv in enumerate(win_freqs):
                bpm_f = fv * 60.0
                if 36 <= bpm_f <= 198:
                    xx = sx0 + (bpm_f - 36.0) / (198.0 - 36.0) * sw
                    yy = sy0 + sh - float(sp[jf]) * sh * 0.96
                    pts.append((int(xx), int(yy)))
            if len(pts) > 1:
                draw.polygon([(pts[0][0], sy0 + sh)] + pts + [(pts[-1][0], sy0 + sh)], fill=(205, 238, 241))
                draw.line(pts, fill=(0, 122, 135), width=2)
            peak_x = int(sx0 + (hr_val - 36.0) / (198.0 - 36.0) * sw)
            draw.line([(peak_x, sy0), (peak_x, sy0 + sh)], fill=(214, 40, 40), width=2)
        else:
            draw.text((sx0 + 50, sy0 + 32), "10 s window spectrum after buffer fills", font=f_sub, fill=(120, 130, 140))

        draw.text((22, 690), "Offline demo on uncompressed RGB, static frame-0 ROI; not real-time and not for clinical diagnosis.", font=font(12.5), fill=(90, 100, 112))

        bgr_out = cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)
        proc.stdin.write(bgr_out.tobytes())
        if k in [int(2 * out_fps), int(12 * out_fps), n_out - 1]:
            cv2.imwrite(str(out_dir / f"face_demo_preview_{k}.png"), bgr_out)

    proc.stdin.close()
    rc = proc.wait()
    ffmpeg_log_f.close()
    if rc != 0:
        raise RuntimeError("ffmpeg failed, see " + str(out_dir / "ffmpeg_face_demo.log"))
    print("Saved annotated video:", out_mp4, "size MB:", round(out_mp4.stat().st_size / 1e6, 2), "duration s:", round(clip_dur, 4), flush=True)


if __name__ == "__main__":
    main()
