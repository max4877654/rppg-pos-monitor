"""rppg_monitor: self-contained POS-based non-contact heart-rate estimation toolkit."""

from .pos import detrend, pos_from_rgb, filter_hr_band, estimate_fft_hr
from .tracker import FaceSkinTracker
from .realtime import RealTimePOSEstimator

__all__ = [
    "detrend",
    "pos_from_rgb",
    "filter_hr_band",
    "estimate_fft_hr",
    "FaceSkinTracker",
    "RealTimePOSEstimator",
]
