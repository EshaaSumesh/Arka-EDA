"""Causal rolling-window features for the probabilistic short-horizon tier.

At each time t the feature vector uses only samples in the trailing window
[t - window, t], never future samples. Features come from both channels:

  - soft_rise_rate:    trailing linear slope of the soft channel,
  - soft_curvature:    trailing second difference (acceleration) of the soft,
  - hard_microburst_rate: count of small hard excursions above local scatter in
                       the window, the precursor microburst statistic,
  - hardness_ratio:    hard mean over soft mean in the window (a crude evolving
                       band hardness proxy from the two broadband channels),
  - neupert_residual:  how far the soft level sits from the Neupert prediction
                       (scaled integrated hard) in the window.

The label for supervised training is built separately and is the only place the
future is consulted, for training targets only, never as a model input.
"""

from __future__ import annotations

import numpy as np

from arka.neupert import cumulative_integral

FEATURE_NAMES = [
    "soft_rise_rate",
    "soft_curvature",
    "hard_microburst_rate",
    "hardness_ratio",
    "neupert_residual",
]


def _trailing_slice(time, x, i, window_s):
    lo_t = time[i] - window_s
    lo = np.searchsorted(time, lo_t, side="left")
    return slice(lo, i + 1)


def feature_at(
    time: np.ndarray,
    soft: np.ndarray,
    hard: np.ndarray,
    integ: np.ndarray,
    i: int,
    window_s: float,
) -> np.ndarray:
    """Compute the causal feature vector at index i."""
    sl = _trailing_slice(time, soft, i, window_s)
    t = time[sl]
    s = soft[sl]
    h = hard[sl]
    g = integ[sl]

    s_ok = np.isfinite(s)
    h_ok = np.isfinite(h)

    # soft rise rate (slope) and curvature (mean second difference)
    if s_ok.sum() >= 2 and np.ptp(t[s_ok]) > 0:
        rise = float(np.polyfit(t[s_ok] - t[s_ok][0], s[s_ok], 1)[0])
    else:
        rise = 0.0
    if s_ok.sum() >= 3:
        sd = np.diff(s[s_ok], n=2)
        curv = float(np.mean(sd)) if sd.size else 0.0
    else:
        curv = 0.0

    # hard microburst rate: fraction of samples above local median + scatter
    if h_ok.sum() >= 3:
        hv = h[h_ok]
        med = np.median(hv)
        mad = 1.4826 * np.median(np.abs(hv - med)) + 1e-9
        micro = float(np.mean(hv > med + 2.0 * mad))
    else:
        micro = 0.0

    # hardness ratio: hard mean / soft mean over the window
    s_mean = float(np.mean(s[s_ok])) if s_ok.any() else np.nan
    h_mean = float(np.mean(h[h_ok])) if h_ok.any() else np.nan
    if s_mean and np.isfinite(s_mean) and s_mean > 0 and np.isfinite(h_mean):
        hardness = h_mean / s_mean
    else:
        hardness = 0.0

    # Neupert residual: current soft minus scaled integrated hard, normalised.
    ok = np.isfinite(s) & np.isfinite(g) & (g > 0)
    if ok.sum() >= 2:
        ratio = float(np.sum(s[ok] * g[ok]) / np.sum(g[ok] ** 2))
        pred = ratio * g[-1] if np.isfinite(g[-1]) else np.nan
        cur = s[-1] if np.isfinite(s[-1]) else np.nan
        if np.isfinite(pred) and np.isfinite(cur):
            scale = abs(s_mean) + 1e-9
            residual = float((cur - pred) / scale)
        else:
            residual = 0.0
    else:
        residual = 0.0

    return np.array([rise, curv, micro, hardness, residual], dtype=float)


def build_feature_matrix(
    time: np.ndarray,
    soft: np.ndarray,
    hard: np.ndarray,
    window_s: float,
    step_s: float,
    cadence: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a (n, 5) feature matrix sampled every step_s, with the sample times.

    Causal by construction: feature_at(i) reads only samples up to i.
    """
    time = np.asarray(time, dtype=float)
    soft = np.asarray(soft, dtype=float)
    hard = np.asarray(hard, dtype=float)
    integ = cumulative_integral(time, hard)

    step = max(1, int(round(step_s / cadence)))
    idxs = list(range(0, time.size, step))
    X = np.zeros((len(idxs), len(FEATURE_NAMES)))
    ts = np.zeros(len(idxs))
    for k, i in enumerate(idxs):
        X[k] = feature_at(time, soft, hard, integ, i, window_s)
        ts[k] = time[i]
    return X, ts
