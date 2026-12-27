#!/usr/bin/env python3
"""Reproducible POS evaluation on the public OSF rPPG colour signals + oximeter PR.

Official dataset schema (OSF wiki https://api.osf.io/v2/wikis/79ntc/content/):
  - Filename numbers are experiment identifiers shared across cameras.
  - Folders Log / Mic / Len correspond to cameras CamLog / CamMic / CamLen
    (ICCVW 2019 companion paper: Logitech C920 / Microsoft VX800 / Lenovo B590).
  - Colour file lines 0-20 are metadata: line 0 = [experiment_id, frames, duration_s];
    line 1 = [num_face_areas, num_bg_areas, technical]; lines 2-19 = ROI rectangles;
    line 20 = technical. Numeric rows start at line 21, with the first
    3*num_face_areas columns being the facial ROI RGB means (background after).
  - Ground-truth files are ChoiceMMed exports: each data row has Date&Time, SpO2,
    PR (average PR over the 4 s preceding that timestamp).
"""
import argparse
import csv
import hashlib
import json
import logging
import math
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import scipy
from scipy import signal, sparse
from scipy.sparse.linalg import spsolve


def detrend(y, lambda_value=100):
    n = len(y)
    if n < 3:
        return np.asarray(y, dtype=float) - np.mean(y)
    D = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n), format="csr")
    A = (sparse.eye(n, format="csc") + (lambda_value ** 2) * (D.T @ D).tocsc()).tocsc()
    trend = spsolve(A, y)
    return y - trend


def pos_from_rgb(rgb, fs):
    """POS (Wang et al. 2017), rPPG-Toolbox POS_WANG.py structure.

    1.6 s backward-looking windows, stride = 1 sample, per-window channel-mean
    normalisation C_n = C / mean(C), projection [[0,1,-1],[-2,1,1]], adaptive
    weight alpha = std(s0)/std(s1) (ddof=0), overlap-add SUMMATION of h into H,
    then detrend(lambda=100) and 1st-order Butterworth bandpass 0.75-3.0 Hz.
    """
    win_sec = 1.6
    n = rgb.shape[0]
    h_total = np.zeros(n, dtype=np.float64)
    length = math.ceil(win_sec * fs)
    projection = np.array([[0, 1, -1], [-2, 1, 1]], dtype=np.float64)
    for index in range(n):
        start = index - length
        if start >= 0:
            segment = rgb[start:index, :]
            means = np.mean(segment, axis=0)
            if np.any(means == 0):
                continue
            cn = (segment / means).T
            s = projection @ cn
            sd0, sd1 = np.std(s[0]), np.std(s[1])
            if sd0 == 0 or sd1 == 0:
                continue
            h = s[0] + (sd0 / sd1) * s[1]
            h = h - np.mean(h)
            h_total[start:index] += h
    bvp = detrend(h_total, 100)
    b, a = signal.butter(1, [0.75 / fs * 2, 3 / fs * 2], btype="bandpass")
    return signal.filtfilt(b, a, bvp)


def filter_hr_band(bvp, fs):
    """Toolbox post_process.py bandpass step (0.6-3.3 Hz, order 1, filtfilt)."""
    y = detrend(np.asarray(bvp, dtype=float), 100)
    b, a = signal.butter(1, [0.6 / fs * 2, 3.3 / fs * 2], btype="bandpass")
    return signal.filtfilt(b, a, y)


def fft_hr_from_filtered(y, fs):
    """Toolbox post_process._calculate_fft_hr: next_pow2 nfft periodogram."""
    nfft = 1 if len(y) == 0 else 2 ** (len(y) - 1).bit_length()
    freq, power = signal.periodogram(y, fs=fs, nfft=nfft, detrend=False)
    mask = (freq >= 0.6) & (freq <= 3.3)
    if not np.any(mask):
        return float("nan")
    return float(freq[mask][np.argmax(power[mask])] * 60.0)


def fft_hr_upstream_style(bvp, fs):
    return fft_hr_from_filtered(filter_hr_band(bvp, fs), fs)


def load_color_file(path):
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    meta1 = lines[0].split()
    exp_id = int(float(meta1[0]))
    expected_frames = int(float(meta1[1]))
    duration = float(meta1[2])
    meta2 = lines[1].split()
    num_face_areas = int(float(meta2[0]))
    num_bg_areas = int(float(meta2[1]))
    numeric = []
    for line in lines[21:]:
        if line.strip():
            numeric.append([float(x) for x in line.split()])
    arr = np.asarray(numeric, dtype=float)
    need_cols = (num_face_areas + num_bg_areas) * 3
    if arr.ndim != 2 or arr.shape[0] < 10 or arr.shape[1] < need_cols:
        raise ValueError(f"Unexpected colour matrix in {path}: shape={arr.shape}, need_cols={need_cols}")
    face_columns = num_face_areas * 3
    face_areas = arr[:, :face_columns].reshape(arr.shape[0], num_face_areas, 3)
    rgb = np.mean(face_areas, axis=1)
    n = min(len(rgb), expected_frames)
    if len(rgb) != expected_frames:
        logging.warning("%s: numeric rows %d != declared frames %d (using %d)", path, len(rgb), expected_frames, n)
    rgb = rgb[:n]
    fs = expected_frames / duration
    if not 8 <= fs <= 120:  # also guarantees Nyquist > 4 Hz for all filters
        raise ValueError(f"Implausible fps={fs} from {path}: frames={expected_frames}, duration={duration}")
    return exp_id, rgb, fs, {
        "declared_frames": expected_frames, "declared_duration_s": duration,
        "numeric_rows": int(arr.shape[0]), "num_face_areas": num_face_areas, "num_bg_areas": num_bg_areas,
        "rgb_all_numeric": np.mean(face_areas, axis=1),
    }


def load_ground_truth(path):
    """Return (end_times_s, pr_values, n_rows_dropped).

    end_times_s are relative to first reading timestamp: end_k = 4 + (t_k - t_0)
    so interval k spans [end_k - 4, end_k]. Timestamps come from the Date&Time
    column (never compacted, so clock gaps of >4 s do not shift later readings).
    """
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    hdr_idx = None
    for i, line in enumerate(lines):
        if "Date&Time" in line and "PR" in line:
            hdr_idx = i
            break
    if hdr_idx is None:
        raise ValueError(f"Ground-truth header not found in {path}")
    end_times = []
    pr_values = []
    dropped = 0
    for line in lines[hdr_idx + 1:]:
        tokens = line.split()
        if len(tokens) < 4:
            continue
        try:
            dt = datetime.strptime(tokens[0] + " " + tokens[1], "%Y/%m/%d %H:%M:%S")
            pr = float(tokens[-1])
        except ValueError:
            dropped += 1
            continue
        if not (20 <= pr <= 240):
            dropped += 1
            continue
        end_times.append(dt)
        pr_values.append(pr)
    if not end_times:
        raise ValueError(f"No PR values parsed from {path}")
    t0 = end_times[0]
    ends = np.array([4.0 + (dt - t0).total_seconds() for dt in end_times], dtype=float)
    pr = np.asarray(pr_values, dtype=float)
    return ends, pr, int(dropped)


def overlap_weighted_pr(starts, ends, pr, a, b):
    w = np.maximum(0.0, np.minimum(b, ends) - np.maximum(a, starts))
    tot = float(np.sum(w))
    if tot <= 1e-9:
        return float("nan"), 0.0, 0
    return float(np.sum(w * pr) / tot), tot, int(np.sum(w > 0))


def summarize(gt, pred, extra=None):
    gt = np.asarray(gt, dtype=float)
    pred = np.asarray(pred, dtype=float)
    err = pred - gt
    result = {
        "num_observations": int(len(gt)),
        "mae_bpm": float(np.mean(np.abs(err))),
        "rmse_bpm": float(np.sqrt(np.mean(err ** 2))),
        "mape_percent": float(np.mean(np.abs(err / gt)) * 100),
        "pearson_r": float(np.corrcoef(gt, pred)[0, 1]) if len(gt) >= 3 and np.std(gt) > 0 and np.std(pred) > 1e-12 else None,
    }
    if extra:
        result.update(extra)
    return result


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def norm(x):
    x = np.asarray(x)
    return (x - np.mean(x)) / np.std(x) if np.std(x) > 0 else x - np.mean(x)


def fmt_r(r):
    return f"{r:.3f}" if r is not None and np.isfinite(r) else "n/a"


def cluster_bootstrap(rows, cluster_key, value_fn, b=2000, seed=42):
    clusters = {}
    for idx, r in enumerate(rows):
        clusters.setdefault(r[cluster_key], []).append(idx)
    keys = sorted(clusters.keys())
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(b):
        sampled = rng.choice(len(keys), size=len(keys), replace=True)
        idxs = np.concatenate([clusters[keys[s]] for s in sampled])
        sub = [rows[i] for i in idxs]
        v = value_fn(sub)
        if v is not None and np.isfinite(v):
            vals.append(v)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [float(lo), float(hi)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/OSF-rPPG", help="Directory containing color_signals/ and ground_truth/ from OSF-rPPG")
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--window-seconds", type=float, default=20.0)
    args = parser.parse_args()

    project = Path(args.project_root).resolve()
    data_dir = Path(args.data_dir).resolve()
    out = project / "results" / "osf_pos"
    fig_dir = out / "figures"
    sig_dir = out / "signals"
    for d in (out, fig_dir, sig_dir):
        d.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(out / "run.log", mode="w", encoding="utf-8"), logging.StreamHandler(sys.stdout)])

    gt_files = {int(p.stem): p for p in (data_dir / "ground_truth").glob("*.csv") if p.stem.isdigit()}
    color_files = sorted((data_dir / "color_signals").glob("*/*.csv"),
                         key=lambda p: (p.parent.name, int(p.stem) if p.stem.isdigit() else p.name))

    download_manifest_path = data_dir / "download_manifest.json"
    download_hashes = {}
    if download_manifest_path.exists():
        dm = json.loads(download_manifest_path.read_text(encoding="utf-8"))
        for f in dm.get("files", []):
            rel = f.get("relative") or f.get("relative_path") or f.get("path") or f.get("name")
            sh = f.get("sha256")
            if rel and sh and f.get("skipped") is not True:
                rel_posix = str(rel).replace("\\", "/")
                # if absolute path was given, make it relative to data_dir
                if ":" in rel_posix and "OSF-rPPG/" in rel_posix:
                    rel_posix = rel_posix.split("OSF-rPPG/")[-1]
                download_hashes[rel_posix] = sh

    full_rows, window_rows, data_file_manifest = [], [], []
    seen_experiments = set()
    total_dropped_gt_rows = 0
    nonstandard_gt_gaps = []
    skipped_color_stems = []
    tails = []
    skipped_low_cov_windows = []

    for cpath in color_files:
        camera = cpath.parent.name
        exp_id_name = int(cpath.stem)
        if exp_id_name not in gt_files:
            skipped_color_stems.append({"camera": camera, "experiment_id": exp_id_name, "reason": "no ground-truth CSV"})
            logging.info("Skipping %s/%s: no ground truth", camera, exp_id_name)
            continue
        exp_id, rgb, fs, meta = load_color_file(cpath)
        rel_c = cpath.relative_to(data_dir).as_posix()
        h_c = sha256(cpath)
        dm_entry = {"file": rel_c, "size_bytes": cpath.stat().st_size, "sha256": h_c,
                    "matches_download_manifest": (download_hashes.get(rel_c) == h_c) if rel_c in download_hashes else None}
        data_file_manifest.append(dm_entry)

        if exp_id not in gt_files:
            skipped_color_stems.append({"camera": camera, "experiment_id": exp_id, "reason": "no ground-truth CSV"})
            logging.info("Skipping %s/%s: no ground truth", camera, exp_id)
            continue
        gpath = gt_files[exp_id]
        rel_g = gpath.relative_to(data_dir).as_posix()
        if not any(d["file"] == rel_g for d in data_file_manifest):
            h_g = sha256(gpath)
            data_file_manifest.append({"file": rel_g, "size_bytes": gpath.stat().st_size, "sha256": h_g,
                                       "matches_download_manifest": (download_hashes.get(rel_g) == h_g) if rel_g in download_hashes else None})

        ends, gt_pr, dropped = load_ground_truth(gpath)
        total_dropped_gt_rows += dropped
        steps = np.diff(ends)
        bad_steps = [float(s) for s in steps if abs(s - 4.0) > 1e-6]
        if bad_steps:
            nonstandard_gt_gaps.append({"experiment_id": exp_id, "non_4s_interval_steps_s": bad_steps})
        starts = ends - 4.0

        t0 = time.perf_counter()
        bvp = pos_from_rgb(rgb, fs)
        pos_seconds = time.perf_counter() - t0
        n = len(bvp)
        duration = n / fs
        gt_full, cov_full, nint_full = overlap_weighted_pr(starts, ends, gt_pr, 0.0, duration)
        pred_full = fft_hr_upstream_style(bvp, fs)
        # single-stage filter sensitivity (no 2nd bandpass on POS output)
        y_single = detrend(bvp, 100)
        pred_full_single_bp = fft_hr_from_filtered(y_single, fs)

        # True sensitivity to computing fs from actual numeric rows: use all numeric RGB rows,
        # re-run POS at fs_alt = numeric_rows / duration, and re-estimate FFT HR.
        rgb_alt = meta["rgb_all_numeric"]
        n_alt = len(rgb_alt)
        fs_alt = n_alt / meta["declared_duration_s"]
        bvp_alt = pos_from_rgb(rgb_alt, fs_alt)
        dur_alt = len(bvp_alt) / fs_alt
        gt_alt, _, _ = overlap_weighted_pr(starts, ends, gt_pr, 0.0, dur_alt)
        pred_alt = fft_hr_upstream_style(bvp_alt, fs_alt)

        full_rows.append({
            "experiment_id": exp_id, "camera": camera, "observation_key": f"{camera}_{exp_id}",
            "fs_hz": fs, "duration_seconds": duration, "num_face_areas": meta["num_face_areas"],
            "num_bg_areas": meta["num_bg_areas"],
            "ground_truth_hr_bpm": gt_full, "predicted_hr_bpm": pred_full,
            "predicted_hr_single_bandpass_bpm": pred_full_single_bp,
            "fs_from_rows_hz": fs_alt, "predicted_hr_fs_from_rows_bpm": pred_alt,
            "abs_err_fs_from_rows_bpm": abs(pred_alt - gt_alt),
            "absolute_error_bpm": abs(pred_full - gt_full),
            "gt_coverage_s": cov_full, "gt_coverage_fraction": cov_full / duration,
            "gt_overlap_intervals": nint_full,
            "pos_runtime_seconds": pos_seconds, "pos_fps": n / pos_seconds,
        })
        seen_experiments.add(exp_id)
        np.savez_compressed(sig_dir / f"{camera}_{exp_id}.npz", rgb_mean=rgb, bvp=bvp, fs=fs,
                            gt_pr=gt_pr, gt_interval_starts=starts, gt_interval_ends=ends)

        window_frames = int(round(args.window_seconds * fs))
        n_full_blocks = n // window_frames
        for start in range(0, n_full_blocks * window_frames, window_frames):
            end = start + window_frames
            start_s, end_s = start / fs, end / fs
            gt_w, cov_w, nint_w = overlap_weighted_pr(starts, ends, gt_pr, start_s, end_s)
            if not np.isfinite(gt_w) or cov_w < 0.5 * args.window_seconds:
                skipped_low_cov_windows.append({"observation_key": f"{camera}_{exp_id}", "window_start_s": start_s, "window_end_s": end_s, "gt_coverage_s": cov_w})
                continue
            pred_w = fft_hr_upstream_style(bvp[start:end], fs)
            window_rows.append({
                "observation_key": f"{camera}_{exp_id}_w{start}", "experiment_id": exp_id, "camera": camera,
                "window_start_s": start_s, "window_end_s": end_s, "gt_coverage_s": cov_w,
                "num_overlapping_gt_intervals": nint_w,
                "ground_truth_hr_bpm": gt_w, "predicted_hr_bpm": pred_w, "absolute_error_bpm": abs(pred_w - gt_w),
            })
        tails.append((n - n_full_blocks * window_frames) / fs)

    if not full_rows:
        raise RuntimeError("No matched colour/ground-truth experiments evaluated")

    full_gt = np.array([r["ground_truth_hr_bpm"] for r in full_rows])
    full_pred = np.array([r["predicted_hr_bpm"] for r in full_rows])
    window_gt = np.array([r["ground_truth_hr_bpm"] for r in window_rows])
    window_pred = np.array([r["predicted_hr_bpm"] for r in window_rows])

    # Single global oracle constant: mean of full-recording reference means, applied everywhere.
    const_c = float(np.mean(full_gt))
    const_full = summarize(full_gt, np.full_like(full_gt, const_c))
    const_win = summarize(window_gt, np.full_like(window_gt, const_c))

    # GT interval-origin sensitivity (shift all reference intervals by delta seconds)
    origin_sens = {}
    for delta in (-2.0, 2.0):
        errs = []
        for r in full_rows:
            z = np.load(sig_dir / f"{r['camera']}_{r['experiment_id']}.npz")
            s_st, s_en = z["gt_interval_starts"] + delta, z["gt_interval_ends"] + delta
            gm, _, _ = overlap_weighted_pr(s_st, s_en, z["gt_pr"], 0.0, len(z["bvp"]) / r["fs_hz"])
            errs.append(abs(r["predicted_hr_bpm"] - gm))
        origin_sens[f"shift_{delta:+.0f}s_full_mae_bpm"] = float(np.mean(errs))

    single_bp_mae = float(np.mean(np.abs(full_gt - np.array([r["predicted_hr_single_bandpass_bpm"] for r in full_rows]))))

    full_summary = summarize(full_gt, full_pred, {
        "mean_pos_fps": float(np.mean([r["pos_fps"] for r in full_rows])),
        "total_pos_runtime_seconds": float(sum(r["pos_runtime_seconds"] for r in full_rows)),
        "unique_experiment_ids": len(seen_experiments),
        "duration_min_s": float(min(r["duration_seconds"] for r in full_rows)),
        "duration_median_s": float(np.median([r["duration_seconds"] for r in full_rows])),
        "duration_mean_s": float(np.mean([r["duration_seconds"] for r in full_rows])),
        "duration_max_s": float(max(r["duration_seconds"] for r in full_rows)),
        "constant_baseline_c_bpm": const_c,
        "constant_mae_bpm": const_full["mae_bpm"],
        "constant_rmse_bpm": const_full["rmse_bpm"],
        "constant_mape_percent": const_full["mape_percent"],
        "naive_constant_mean_pr_mae_bpm": const_full["mae_bpm"],
        "single_stage_bandpass_mae_bpm": single_bp_mae,
        "fs_from_numeric_rows_sensitivity_mae_bpm": float(np.mean([r["abs_err_fs_from_rows_bpm"] for r in full_rows])),
        "gt_coverage_min_fraction": float(min(r["gt_coverage_fraction"] for r in full_rows)),
        "gt_coverage_mean_fraction": float(np.mean([r["gt_coverage_fraction"] for r in full_rows])),
        "num_recordings_gt_coverage_lt_100pct": int(sum(1 for r in full_rows if r["gt_coverage_fraction"] < 0.999999)),
        "num_recordings_gt_coverage_lt_99pct": int(sum(1 for r in full_rows if r["gt_coverage_fraction"] < 0.99)),
        "mae_bpm_gt_coverage_ge_99pct": float(np.mean([r["absolute_error_bpm"] for r in full_rows if r["gt_coverage_fraction"] >= 0.99])),
        "n_recordings_gt_coverage_ge_99pct": int(sum(1 for r in full_rows if r["gt_coverage_fraction"] >= 0.99)),
        "gt_origin_sensitivity": origin_sens,
        "mae_cluster_bootstrap_95ci": cluster_bootstrap(full_rows, "experiment_id", lambda rr: summarize([x["ground_truth_hr_bpm"] for x in rr], [x["predicted_hr_bpm"] for x in rr])["mae_bpm"]),
        "rmse_cluster_bootstrap_95ci": cluster_bootstrap(full_rows, "experiment_id", lambda rr: summarize([x["ground_truth_hr_bpm"] for x in rr], [x["predicted_hr_bpm"] for x in rr])["rmse_bpm"]),
    })
    window_summary = summarize(window_gt, window_pred, {
        "window_seconds": args.window_seconds,
        "constant_baseline_c_bpm": const_c,
        "constant_mae_bpm": const_win["mae_bpm"],
        "constant_rmse_bpm": const_win["rmse_bpm"],
        "constant_mape_percent": const_win["mape_percent"],
        "naive_constant_mean_pr_mae_bpm": const_win["mae_bpm"],
        "discarded_tail_seconds_mean": float(np.mean(tails)),
        "discarded_tail_seconds_max": float(np.max(tails)),
        "mean_abs_window_vs_full_ref_diff_bpm": float(np.mean([abs(w["ground_truth_hr_bpm"] - next(f["ground_truth_hr_bpm"] for f in full_rows if f["observation_key"] == f"{w['camera']}_{w['experiment_id']}")) for w in window_rows])),
        "num_windows_skipped_low_gt_coverage": len(skipped_low_cov_windows),
        "note": "Non-overlapping 20 s windows are nested within 63 recordings (and 43 experiment IDs); not independent subjects.",
    })

    camera_breakdown = {}
    for camera in sorted({r["camera"] for r in full_rows}):
        group = [r for r in full_rows if r["camera"] == camera]
        g_gt = [r["ground_truth_hr_bpm"] for r in group]
        g_pr = [r["predicted_hr_bpm"] for r in group]
        c_sum = summarize(g_gt, [const_c] * len(g_gt))
        fs_vals = [r["fs_hz"] for r in group]
        cam_entry = summarize(g_gt, g_pr, {
            "num_face_area_counts": {str(k): sum(1 for r in group if r["num_face_areas"] == k) for k in sorted(set(r["num_face_areas"] for r in group))},
            "fs_mean_hz": float(np.mean(fs_vals)), "fs_min_hz": float(np.min(fs_vals)), "fs_max_hz": float(np.max(fs_vals)),
            "mean_pred_hr_bpm": float(np.mean(g_pr)), "mean_ref_hr_bpm": float(np.mean(g_gt)),
            "constant_mae_bpm": c_sum["mae_bpm"], "constant_rmse_bpm": c_sum["rmse_bpm"], "constant_mape_percent": c_sum["mape_percent"],
            "mae_cluster_bootstrap_95ci": cluster_bootstrap(group, "experiment_id", lambda rr: summarize([x["ground_truth_hr_bpm"] for x in rr], [x["predicted_hr_bpm"] for x in rr])["mae_bpm"]),
        })
        # ROI-count subgroups inside camera folder
        cam_entry["by_num_face_areas"] = {}
        for na in sorted(set(r["num_face_areas"] for r in group)):
            sub = [r for r in group if r["num_face_areas"] == na]
            sub_gt = [r["ground_truth_hr_bpm"] for r in sub]
            c_sub = summarize(sub_gt, [const_c] * len(sub_gt))
            cam_entry["by_num_face_areas"][str(na)] = summarize(
                sub_gt, [r["predicted_hr_bpm"] for r in sub],
                {"mean_fs_hz": float(np.mean([r["fs_hz"] for r in sub])), "fs_min_hz": float(min(r["fs_hz"] for r in sub)), "fs_max_hz": float(max(r["fs_hz"] for r in sub)),
                 "constant_mae_bpm": c_sub["mae_bpm"], "constant_rmse_bpm": c_sub["rmse_bpm"]}
            )
        camera_breakdown[camera] = cam_entry

    # Pairing structure of shared experiment IDs across camera folders
    exp_cams = {}
    for r in full_rows:
        exp_cams.setdefault(r["experiment_id"], []).append(r["camera"])
    pair_counts = {}
    singletons = 0
    for eid, cams in exp_cams.items():
        if len(cams) == 1:
            singletons += 1
        else:
            key = "+".join(sorted(cams))
            pair_counts[key] = pair_counts.get(key, 0) + 1
    pairing = {"singleton_experiment_ids": singletons, "shared_experiment_combinations": pair_counts,
               "note": "Each experiment ID maps to one ground-truth CSV; multi-camera rows with same ID share that reference trace."}

    summary_doc = {"full_video": full_summary, "windows": window_summary, "by_camera": camera_breakdown, "pairing": pairing,
                   "data_quality": {"total_dropped_gt_rows": total_dropped_gt_rows, "nonstandard_gt_clock_gaps": nonstandard_gt_gaps,
                                    "unmatched_color_files": skipped_color_stems, "gt_ids_without_color": sorted(set(gt_files) - seen_experiments),
                    "windows_skipped_low_gt_coverage": skipped_low_cov_windows, "num_windows_skipped_low_gt_coverage": len(skipped_low_cov_windows)}}
    (out / "summary_metrics.json").write_text(json.dumps(summary_doc, indent=2), encoding="utf-8")

    for filename, rows in (("metrics_per_experiment.csv", full_rows), ("metrics_per_window.csv", window_rows)):
        with (out / filename).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    # Write metrics.csv without clobbering other methods' rows if present
    metrics_csv = project / "results" / "metrics.csv"
    existing = []
    if metrics_csv.exists():
        with metrics_csv.open("r", newline="", encoding="utf-8") as f:
            rd = list(csv.reader(f))
        if len(rd) > 1:
            existing = [r for r in rd[1:] if r and r[0] != "POS"]
    with metrics_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "dataset", "scope", "num_observations", "mae_bpm", "rmse_bpm", "mape_percent", "pearson_r", "mean_pos_fps", "status", "source_log"])
        writer.writerows(existing)
        writer.writerow(["POS", "OSF-rPPG_colour_signals", "full_experiment_PR_overlap_weighted", full_summary["num_observations"], full_summary["mae_bpm"], full_summary["rmse_bpm"], full_summary["mape_percent"], full_summary["pearson_r"], full_summary["mean_pos_fps"], "measured", str(out / "summary_metrics.json")])
        writer.writerow(["POS", "OSF-rPPG_colour_signals", f"{args.window_seconds:g}s_nonoverlap_windows", window_summary["num_observations"], window_summary["mae_bpm"], window_summary["rmse_bpm"], window_summary["mape_percent"], window_summary["pearson_r"], "", "measured", str(out / "summary_metrics.json")])

    # ---- Figure 1: single-column readable vertical pipeline flowchart ----
    fig, ax = plt.subplots(figsize=(4.6, 5.4))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    steps = [
        "Precomputed facial ROI RGB means\n(10 or 14 face areas; bg columns excluded)",
        "POS projection (1.6 s window, stride 1)\nMean-divided RGB; overlap-add sum of h",
        "Detrend (λ=100) + bandpass 0.75–3.0 Hz\n1st-order Butterworth filtfilt → BVP",
        "HR post-processor (per signal/window)\nDetrend + 0.6–3.3 Hz BP; periodogram",
        "Full recording FFT HR (primary)\n20 s non-overlap FFT HR (secondary)",
    ]
    ys = [0.85, 0.67, 0.49, 0.31, 0.13]
    for (y, txt) in zip(ys, steps):
        patch = FancyBboxPatch((0.06, y - 0.065), 0.88, 0.13, boxstyle="round,pad=0.012", facecolor="#e8f2fb", edgecolor="#1769aa", linewidth=1.4)
        ax.add_patch(patch)
        ax.text(0.5, y, txt, ha="center", va="center", fontsize=9.8, color="#102a43")
    for y_top in ys[:-1]:
        ax.annotate("", xy=(0.5, y_top - 0.115), xytext=(0.5, y_top - 0.07), arrowprops=dict(arrowstyle="->", color="#1769aa", lw=1.6))
    ax.text(0.5, 0.015, "Reference: oximeter PR averaged over identical time span", ha="center", fontsize=9, color="#444444")
    plt.tight_layout(pad=0.3)
    plt.savefig(fig_dir / "fig1_pipeline.png", dpi=240)
    plt.close()

    # ---- Figure 2: median-error representative recording, horizontal 3-panel full-width figure ----
    med_err = float(np.median([r["absolute_error_bpm"] for r in full_rows]))
    rep = min(full_rows, key=lambda r: abs(r["absolute_error_bpm"] - med_err))
    name = rep["observation_key"]
    z = np.load(sig_dir / f"{rep['camera']}_{rep['experiment_id']}.npz")
    rgb, bvp, fs = z["rgb_mean"], z["bvp"], float(z["fs"])
    seconds = min(20.0, len(bvp) / fs)
    idx = np.arange(int(seconds * fs))
    t = idx / fs
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.3))
    for c, label, color in zip(range(3), ["R", "G", "B"], ["#c43c3c", "#2b8c44", "#3465a4"]):
        axes[0].plot(t, norm(rgb[idx, c]), label=label, lw=1.2, color=color)
    axes[0].set(title=f"Facial RGB z-score ({name})\nfirst {seconds:.0f} s of {len(bvp)/fs:.0f} s recording", ylabel="z-score", xlabel="Time (s)", xlim=(0, seconds))
    axes[0].legend(ncol=3, fontsize=9, loc="upper right")
    axes[1].plot(t, norm(bvp[idx]), color="#1769aa", lw=1.2)
    axes[1].set(title=f"POS BVP (z-score) — {seconds:.0f} s segment", ylabel="z-score", xlabel="Time (s)", xlim=(0, seconds))
    # Spectrum computed over full recording from same filtered segment used for full HR
    yf = filter_hr_band(bvp, fs)
    nfft = 2 ** (len(yf) - 1).bit_length()
    freq, psd = signal.periodogram(yf, fs=fs, nfft=nfft, detrend=False)
    mask = (freq >= 0.4) & (freq <= 3.5)
    axes[2].plot(freq[mask] * 60, psd[mask] / np.max(psd[mask]), color="#1769aa", lw=1.4, label="Power spectrum (norm.)")
    f_pos = rep["predicted_hr_bpm"]
    f_ref = rep["ground_truth_hr_bpm"]
    axes[2].axvline(f_pos, color="#d62728", ls="--", lw=1.8, label=f"POS peak {f_pos:.1f} bpm")
    axes[2].axvspan(f_ref - 3, f_ref + 3, color="#888888", alpha=0.22, label=f"Mean PR ±3 ({f_ref:.1f})")
    axes[2].set(title=f"Full-recording spectrum\npos err {rep['absolute_error_bpm']:.2f} bpm vs MAE {full_summary['mae_bpm']:.2f}", xlabel="Frequency (bpm)", ylabel="Normalised power", xlim=(30, 150))
    axes[2].legend(fontsize=8.5, loc="upper right")
    for ax in axes:
        ax.tick_params(labelsize=10)
        ax.title.set_fontsize(11)
        ax.xaxis.label.set_fontsize(11); ax.yaxis.label.set_fontsize(11)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig2_signals_spectra.png", dpi=240)
    plt.close()

    # ---- Figure 3: single-column 2-row stacked scatter ----
    fig, axes = plt.subplots(2, 1, figsize=(4.5, 5.6))
    for ax, rows, title in ((axes[0], full_rows, "Full recordings (primary)"), (axes[1], window_rows, f"{args.window_seconds:g} s windows (nested, secondary)")):
        gt = np.array([r["ground_truth_hr_bpm"] for r in rows])
        pred = np.array([r["predicted_hr_bpm"] for r in rows])
        ax.scatter(gt, pred, s=16 if len(rows) < 100 else 10, alpha=0.8, color="#1769aa")
        lo, hi = min(gt.min(), pred.min()) - 6, max(gt.max(), pred.max()) + 6
        ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="Identity line")
        ax.axhline(const_c, color="#888888", ls=":", lw=1, label=f"Const. {const_c:.1f}")
        s = summarize(gt, pred)
        ax.set(title=f"{title}\nMAE={s['mae_bpm']:.2f} bpm, r={fmt_r(s['pearson_r'])}", xlabel="Reference mean PR (bpm)", ylabel="POS HR (bpm)", xlim=(lo, hi), ylim=(lo, hi))
        ax.legend(fontsize=8.5, loc="upper left")
        ax.tick_params(labelsize=9.5); ax.title.set_fontsize(10.5)
        ax.xaxis.label.set_fontsize(10.5); ax.yaxis.label.set_fontsize(10.5)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig3_scatter.png", dpi=240)
    plt.close()

    # ---- Figure 4: Bland-Altman with explicit limit values ----
    means, diffs = (full_gt + full_pred) / 2, full_pred - full_gt
    md, sd = float(np.mean(diffs)), float(np.std(diffs, ddof=1))
    lo_ba, hi_ba = md - 1.96 * sd, md + 1.96 * sd
    fig, ax = plt.subplots(figsize=(4.6, 3.9))
    ax.scatter(means, diffs, s=20, color="#1769aa", alpha=0.85)
    ax.axhline(md, color="black", label=f"Mean diff: {md:+.2f} bpm")
    ax.axhline(hi_ba, color="gray", ls="--", label=f"+1.96 SD: {hi_ba:+.1f} bpm")
    ax.axhline(lo_ba, color="gray", ls="--", label=f"−1.96 SD: {lo_ba:+.1f} bpm")
    ax.set(xlabel="Mean of reference PR and POS (bpm)", ylabel="POS − reference PR (bpm)", title="Bland–Altman (full recordings)")
    ax.legend(fontsize=9, loc="lower left")
    ax.tick_params(labelsize=10); ax.title.set_fontsize(11.5)
    ax.xaxis.label.set_fontsize(10.5); ax.yaxis.label.set_fontsize(10.5)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig4_bland_altman.png", dpi=240)
    plt.close()

    # ---- Figure 5: POS vs constant baseline by camera group and ROI subgroup ----
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.5))
    labels = ["Log\nall", "Log\n10R", "Log\n14R", "Len\nall", "Len\n10R", "Len\n14R", "Mic\nall", "Mic\n10R", "Mic\n14R"]
    mae_pos, mae_const, ns = [], [], []
    for cam in ["Log", "Len", "Mic"]:
        cb = camera_breakdown[cam]
        mae_pos.append(cb["mae_bpm"]); mae_const.append(cb["constant_mae_bpm"]); ns.append(cb["num_observations"])
        for na in [10, 14]:
            sub = cb["by_num_face_areas"].get(str(na))
            if sub:
                mae_pos.append(sub["mae_bpm"]); mae_const.append(sub["constant_mae_bpm"]); ns.append(sub["num_observations"])
            else:
                mae_pos.append(0); mae_const.append(0); ns.append(0)
    x = np.arange(len(labels))
    axes[0].bar(x - 0.18, mae_pos, width=0.36, color="#1769aa", label="POS MAE")
    axes[0].bar(x + 0.18, mae_const, width=0.36, color="#d9822b", label=f"Constant {const_c:.1f} bpm MAE")
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels, fontsize=9.2, rotation=0, ha="center")
    axes[0].text(0.5, -0.27, "10R/14R = 10- or 14-area ROI subsets; same global constant c for all bars", transform=axes[0].transAxes, ha="center", fontsize=8.5, color="#444444")
    axes[0].set_ylabel("MAE (bpm)"); axes[0].set_title("POS vs global-constant baseline (full rec.)")
    axes[0].legend(fontsize=8.5); axes[0].tick_params(axis="y", labelsize=9)

    cams = ["Log", "Len", "Mic"]
    x2 = np.arange(len(cams))
    rmse_pos = [camera_breakdown[c]["rmse_bpm"] for c in cams]
    rmse_c = [camera_breakdown[c]["constant_rmse_bpm"] for c in cams]
    axes[1].bar(x2 - 0.18, rmse_pos, width=0.36, color="#1769aa", label="POS RMSE")
    axes[1].bar(x2 + 0.18, rmse_c, width=0.36, color="#d9822b", label="Constant RMSE")
    axes[1].set_xticks(x2); axes[1].set_xticklabels(["Log", "Len", "Mic"], fontsize=10)
    axes[1].set_ylabel("RMSE (bpm)"); axes[1].set_title("RMSE comparison per camera group")
    axes[1].legend(fontsize=8.5); axes[1].tick_params(axis="y", labelsize=9)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig5_baselines.png", dpi=240)
    plt.close()

    upstream = project / "external" / "rPPG-Toolbox"
    try:
        commit = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        commit = "unknown"
    manifest = {
        "command": " ".join(sys.argv), "python": sys.version, "platform": platform.platform(),
        "numpy": np.__version__, "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
        "upstream_commit": commit, "script_sha256": sha256(Path(__file__).resolve()),
        "dataset_source": "https://osf.io/fdrbh/", "dataset_wiki_url": "https://api.osf.io/v2/wikis/79ntc/content/",
        "ground_truth_device": "ChoiceMMed MD300C318 pulse oximeter, PR average over preceding 4 s",
        "color_file_count_total": len(color_files), "matched_observations": len(full_rows), "unique_experiment_ids": len(seen_experiments),
        "gt_file_count_total": len(gt_files),
        "config": {
            "face_column_rule": "first 3*num_face_areas columns (metadata line 1 first field); background columns excluded",
            "pos_window_s": 1.6, "pos_stride_samples": 1, "pos_normalisation": "per-window channel mean division",
            "pos_accumulation": "overlap-add summation (as rPPG-Toolbox POS_WANG.py)", "pos_detrend_lambda": 100,
            "pos_bandpass_hz": [0.75, 3.0], "pos_filter_order": 1,
            "hr_bandpass_hz": [0.6, 3.3], "hr_filter_order": 1, "hr_search_band_hz": [0.6, 3.3],
            "fft_nfft_rule": "next power of two >= N", "fft_periodogram_window": "rectangular (scipy.signal.periodogram default)",
            "gt_interval_rule": "interval k = [end_k - 4, end_k], end_k = 4 + (t_k - t_0) from parsed Date&Time; overlap-weighted mean over [a,b]",
            "window_rule": f"non-overlapping {args.window_seconds:g} s blocks from t=0; require GT overlap coverage >= {0.5*args.window_seconds:.1f} s",
            "constant_baseline_rule": f"single global constant c = mean of 63 full-recording reference means = {const_c:.6f} bpm",
        },
        "data_files": data_file_manifest,
        "window_seconds": args.window_seconds, "summary": {"full_video": full_summary, "windows": window_summary},
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logging.info("FULL SUMMARY %s", json.dumps(full_summary))
    logging.info("WINDOW SUMMARY %s", json.dumps(window_summary))
    logging.info("CAMERA BREAKDOWN %s", json.dumps(camera_breakdown))


if __name__ == "__main__":
    main()
