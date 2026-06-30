"""Causal rolling statistics.

Every function here computes a statistic at index i from samples j <= i only, so
nothing leaks a future sample into a detection decision. Inputs may contain NaN
(duty-cycle gaps); NaNs are ignored within the trailing window rather than
bridged, and an index with no finite samples in its window returns NaN.

These are deliberately simple O(n*w) loops on a single day of 1 Hz data, which is
fast enough and keeps the causality obvious. Performance work is finale-stage if
ever needed.
"""

from __future__ import annotations

import numpy as np


def _window_samples(cadence: float, seconds: float) -> int:
    return max(1, int(round(seconds / cadence)))


def causal_moving_average(x: np.ndarray, window: int) -> np.ndarray:
    """Trailing mean over the last `window` samples, ignoring NaN.

    out[i] = mean(finite x[i-window+1 .. i]). NaN where the trailing window has
    no finite sample.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    out = np.full(n, np.nan)
    if window < 1:
        window = 1
    finite = np.isfinite(x).astype(float)
    filled = np.where(np.isfinite(x), x, 0.0)
    csum = np.concatenate([[0.0], np.cumsum(filled)])
    ccnt = np.concatenate([[0.0], np.cumsum(finite)])
    for i in range(n):
        lo = max(0, i - window + 1)
        s = csum[i + 1] - csum[lo]
        c = ccnt[i + 1] - ccnt[lo]
        out[i] = s / c if c > 0 else np.nan
    return out


def causal_rolling_median(x: np.ndarray, window: int) -> np.ndarray:
    """Trailing median over the last `window` samples, ignoring NaN.

    Used for the slowly varying quiescent baseline. Robust to flare spikes
    because a brief excursion does not move a long-window median much.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    out = np.full(n, np.nan)
    if window < 1:
        window = 1
    for i in range(n):
        lo = max(0, i - window + 1)
        seg = x[lo : i + 1]
        seg = seg[np.isfinite(seg)]
        if seg.size:
            out[i] = float(np.median(seg))
    return out


def causal_rolling_mad(x: np.ndarray, window: int, scale: float = 1.4826) -> np.ndarray:
    """Trailing median absolute deviation (robust sigma) over the last `window`.

    Returns scale * MAD so it estimates a Gaussian-equivalent standard deviation.
    NaN where the window has fewer than two finite samples.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    out = np.full(n, np.nan)
    if window < 1:
        window = 1
    for i in range(n):
        lo = max(0, i - window + 1)
        seg = x[lo : i + 1]
        seg = seg[np.isfinite(seg)]
        if seg.size >= 2:
            med = np.median(seg)
            out[i] = scale * float(np.median(np.abs(seg - med)))
    return out


def window_samples(cadence: float, seconds: float) -> int:
    """Public helper: number of samples spanning `seconds` at `cadence`."""
    return _window_samples(cadence, seconds)
