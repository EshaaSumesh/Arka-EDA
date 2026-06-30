"""Neupert-effect analysis.

The Neupert effect: the soft X-ray flux behaves like the running time integral of
the hard X-ray flux, so the hard impulsive burst rises and peaks while the soft
channel is still climbing. We measure this, we do not assume it.

This module computes, on an aligned soft/hard pair:
  - the cumulative time integral of the hard channel (the Neupert proxy),
  - the lead time between the hard impulsive peak and the soft peak,
  - a single Neupert-consistency number (correlation between the integrated hard
    flux and the observed soft flux over the rise),

all causally where it matters: the cumulative integral at time t uses only
samples up to and including t, never future samples.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from arka.preprocess.align import AlignedPair


@dataclass
class NeupertResult:
    integrated_hard: np.ndarray      # cumulative integral of hard channel (causal)
    hard_peak_time: float            # Unix seconds
    soft_peak_time: float            # Unix seconds
    lead_time_seconds: float         # soft_peak - hard_peak (positive => hard leads)
    consistency: float               # correlation of integrated-hard vs soft on the rise
    soft_peak_rate: float
    hard_peak_rate: float
    notes: str = ""

    @property
    def lead_time_minutes(self) -> float:
        return self.lead_time_seconds / 60.0


def _nan_smooth(x: np.ndarray, window: int) -> np.ndarray:
    """Moving-average smoother that ignores NaNs, preserving array length."""
    if window <= 1:
        return x.copy()
    kernel = np.ones(window, dtype=float)
    valid = np.isfinite(x).astype(float)
    filled = np.where(np.isfinite(x), x, 0.0)
    num = np.convolve(filled, kernel, mode="same")
    den = np.convolve(valid, kernel, mode="same")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    out[den == 0] = np.nan
    return out


def cumulative_integral(time: np.ndarray, rate: np.ndarray) -> np.ndarray:
    """Causal cumulative trapezoidal integral of rate over time.

    NaN gaps contribute zero increment (the gap adds no flux) but do not reset
    the accumulator, so the integral is monotonic and uses only past samples.
    """
    out = np.zeros(time.shape, dtype=float)
    acc = 0.0
    prev_t = None
    prev_r = None
    for i in range(time.size):
        r = rate[i]
        t = time[i]
        if prev_t is not None and prev_r is not None and np.isfinite(r) and np.isfinite(prev_r):
            dt = t - prev_t
            acc += 0.5 * (r + prev_r) * dt
        out[i] = acc
        prev_t = t
        if np.isfinite(r):
            prev_r = r
    return out


def _peak_time(time: np.ndarray, rate: np.ndarray, smooth_window: int) -> tuple[float, float]:
    sm = _nan_smooth(rate, smooth_window)
    if not np.any(np.isfinite(sm)):
        raise ValueError("Channel has no finite samples for peak finding")
    idx = int(np.nanargmax(sm))
    return float(time[idx]), float(sm[idx])


def analyse_neupert(
    pair: AlignedPair,
    smooth_seconds: float = 30.0,
) -> NeupertResult:
    """Run the full Neupert measurement on an aligned soft/hard pair."""
    window = max(1, int(round(smooth_seconds / pair.cadence)))

    integ = cumulative_integral(pair.time, pair.hard)

    hard_peak_t, hard_peak_r = _peak_time(pair.time, pair.hard, window)
    soft_peak_t, soft_peak_r = _peak_time(pair.time, pair.soft, window)

    lead = soft_peak_t - hard_peak_t

    # Consistency: correlate the cumulative hard integral with the soft flux over
    # the rise, from the start of the window up to the soft peak. If Neupert
    # holds, the integrated hard flux tracks the soft rise and this is high.
    rise_mask = pair.time <= soft_peak_t
    s = pair.soft[rise_mask]
    h = integ[rise_mask]
    both = np.isfinite(s) & np.isfinite(h)
    if both.sum() >= 3 and np.std(s[both]) > 0 and np.std(h[both]) > 0:
        consistency = float(np.corrcoef(s[both], h[both])[0, 1])
    else:
        consistency = float("nan")

    notes = ""
    if lead <= 0:
        notes = "Soft peak does not lag the hard peak in this window; Neupert lead not observed."

    return NeupertResult(
        integrated_hard=integ,
        hard_peak_time=hard_peak_t,
        soft_peak_time=soft_peak_t,
        lead_time_seconds=lead,
        consistency=consistency,
        soft_peak_rate=soft_peak_r,
        hard_peak_rate=hard_peak_r,
        notes=notes,
    )
