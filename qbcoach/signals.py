"""Cleaning landmark signals: fill short gaps, then smooth.

MediaPipe jitters frame to frame and occasionally loses a joint (e.g. the
throwing hand going behind the head). We fill short gaps by linear
interpolation and smooth with a Savitzky-Golay filter, which removes jitter
but keeps peaks (like the wrist-speed peak at release) better than a moving
average does.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter

from .pose import PoseSequence


def interpolate_1d(y: np.ndarray, valid: np.ndarray, max_gap: int) -> np.ndarray:
    """Linearly fill invalid runs of up to max_gap samples. Longer gaps stay NaN."""
    out = np.full(y.shape, np.nan)
    out[valid] = y[valid]
    good = np.flatnonzero(valid)
    for a, b in zip(good[:-1], good[1:]):
        gap = b - a - 1
        if 0 < gap <= max_gap:
            t = np.arange(1, gap + 1) / (gap + 1)
            out[a + 1:b] = y[a] + (y[b] - y[a]) * t
    return out


def smooth_1d(y: np.ndarray, window: int, poly: int = 2) -> np.ndarray:
    """Savitzky-Golay smoothing applied separately to each run of finite values."""
    if window < poly + 2:
        return y.copy()
    if window % 2 == 0:
        window += 1
    out = y.copy()
    finite = np.isfinite(y)
    i, n = 0, len(y)
    while i < n:
        if not finite[i]:
            i += 1
            continue
        j = i
        while j < n and finite[j]:
            j += 1
        if j - i >= window:
            out[i:j] = savgol_filter(y[i:j], window, poly)
        i = j
    return out


def clean_sequence(seq: PoseSequence, interp_visibility: float, max_gap: int, window: int) -> PoseSequence:
    """Return a copy with gaps filled and every coordinate smoothed over time.

    Visibility is left untouched, so later checks still know which frames
    were actually seen rather than filled in.
    """
    out = seq.copy()
    for lm in range(seq.image.shape[1]):
        valid = seq.detected & (seq.visibility[:, lm] >= interp_visibility)
        for arr in (out.image, out.world):
            src = arr.copy()
            for c in range(arr.shape[2]):
                filled = interpolate_1d(src[:, lm, c], valid, max_gap)
                arr[:, lm, c] = smooth_1d(filled, window)
    return out


def speed(points: np.ndarray, fps: float) -> np.ndarray:
    """Speed of a (T, D) trajectory, in units per second."""
    return np.linalg.norm(np.gradient(points, axis=0), axis=1) * fps
