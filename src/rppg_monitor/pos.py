"""POS (Plane-Orthogonal-to-Skin) core signal processing.

References:
- W. Wang, A. C. den Brinker, S. Stuijk, G. de Haan, "Algorithmic Principles of Remote PPG",
  IEEE Transactions on Biomedical Engineering, 64(7), 1479-1491, 2017.
- X. Liu et al., "rPPG-Toolbox: Deep Learning Toolbox for Remote Physiological Signal Sensing",
  arXiv:2210.00716, 2022 (POS_WANG.py and post_process.py conventions).
"""
import math

import numpy as np
from scipy import signal, sparse
from scipy.sparse.linalg import spsolve


def detrend(y, lambda_value=100.0):
    """Smoothness prior detrending (Tarvainen et al.) via sparse linear solve."""
    y = np.asarray(y, dtype=np.float64)
    n = len(y)
    if n < 3:
        return y - np.mean(y) if n else y
    D = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n), format="csr")
    A = (sparse.eye(n, format="csc") + (lambda_value ** 2) * (D.T @ D).tocsc()).tocsc()
    trend = spsolve(A, y)
    return y - trend


def pos_from_rgb(rgb, fs):
    """Extract raw BVP trace via POS projection on 1.6 s overlapping windows.

    Mean-divides RGB per window, projects with [[0,1,-1],[-2,1,1]], applies adaptive
    alpha = std(s0)/std(s1), overlap-adds h into H, then detrends and bandpasses 0.75-3.0 Hz.
    """
    rgb = np.asarray(rgb, dtype=np.float64)
    n = rgb.shape[0]
    if n < int(math.ceil(1.6 * fs)) + 4:
        return np.zeros(n, dtype=np.float64)
    win_sec = 1.6
    h_total = np.zeros(n, dtype=np.float64)
    length = int(math.ceil(win_sec * fs))
    projection = np.array([[0, 1, -1], [-2, 1, 1]], dtype=np.float64)
    for index in range(n):
        start = index - length
        if start >= 0:
            segment = rgb[start:index, :]
            means = np.mean(segment, axis=0)
            if np.any(means <= 1e-6):
                continue
            cn = (segment / means).T
            s = projection @ cn
            sd0, sd1 = np.std(s[0]), np.std(s[1])
            if sd0 == 0 or sd1 == 0:
                continue
            h = s[0] + (sd0 / sd1) * s[1]
            h = h - np.mean(h)
            h_total[start:index] += h
    bvp = detrend(h_total, 100.0)
    nyq = fs / 2.0
    hi = min(3.0, nyq * 0.95)
    if hi <= 0.75 or len(bvp) <= 20:
        return np.zeros(n, dtype=np.float64)
    b, a = signal.butter(1, [0.75 / nyq, hi / nyq], btype="bandpass")
    return signal.filtfilt(b, a, bvp)


def filter_hr_band(bvp, fs, band_hz=(0.6, 3.3)):
    """Second detrend + 0.6-3.3 Hz band-pass used by rPPG-Toolbox post-processing."""
    y = detrend(np.asarray(bvp, dtype=np.float64), 100.0)
    nyq = fs / 2.0
    lo, hi = band_hz
    hi = min(hi, nyq * 0.95)
    if hi <= lo or len(y) < 16:
        return np.zeros_like(y)
    b, a = signal.butter(1, [lo / nyq, hi / nyq], btype="bandpass")
    return signal.filtfilt(b, a, y)


def estimate_fft_hr(bvp, fs, hr_search_hz=(0.8, 3.0), half_width_bpm=5.0):
    """Estimate heart rate from filtered BVP spectrum and compute signal-quality metrics.

    Returns dict with hr_bpm, peak_concentration (power within +/-half_width_bpm around peak
    over power in the full search band), snr_db (peak bin vs median band power), bin spacing,
    and spectrum arrays for plotting.
    """
    y = filter_hr_band(bvp, fs)
    nfft = 1 if len(y) == 0 else 2 ** (len(y) - 1).bit_length()
    freq, power = signal.periodogram(y, fs=fs, nfft=nfft, detrend=False)
    f_lo, f_hi = hr_search_hz
    mask = (freq >= f_lo) & (freq <= f_hi)
    if not np.any(mask) or np.sum(power[mask]) <= 0:
        return {
            "hr_bpm": None,
            "peak_concentration": 0.0,
            "snr_db": 0.0,
            "bin_spacing_bpm": 0.0,
            "freqs_bpm": [],
            "power_norm": [],
        }
    f_sel = freq[mask] * 60.0
    p_sel = power[mask]
    k = int(np.argmax(p_sel))
    peak_bpm = float(f_sel[k])
    half_hz = half_width_bpm / 60.0
    inner = np.abs(freq[mask] - freq[mask][k]) <= half_hz
    conc = float(np.sum(p_sel[inner]) / (np.sum(p_sel) + 1e-12))
    med = float(np.median(p_sel)) + 1e-12
    snr_db = float(10.0 * np.log10((p_sel[k] + 1e-12) / med))
    p_norm = (p_sel / (np.max(p_sel) + 1e-12)).round(4).tolist()
    return {
        "hr_bpm": round(peak_bpm, 2),
        "peak_concentration": round(conc, 4),
        "snr_db": round(snr_db, 2),
        "bin_spacing_bpm": round(float(f_sel[1] - f_sel[0]), 2) if len(f_sel) > 1 else 0.0,
        "freqs_bpm": np.round(f_sel, 2).tolist(),
        "power_norm": p_norm,
    }
