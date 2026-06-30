"""Put soft and hard channels on a common time grid and work in log flux.

The two instruments are sampled independently. We build one regular grid at the
configured cadence spanning the overlap of both channels, then map each channel
onto it. Resampling preserves real duty-cycle gaps as NaN; bins with no nearby
real sample are left NaN rather than filled, so we never invent data across a gap.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from arka.timeseries import LightCurve


@dataclass
class AlignedPair:
    """Soft and hard channels on a shared time grid (Unix seconds)."""

    time: np.ndarray
    soft: np.ndarray
    hard: np.ndarray
    cadence: float

    @property
    def n(self) -> int:
        return int(self.time.size)


def _resample_to_grid(
    lc: LightCurve, grid: np.ndarray, cadence: float, max_gap_bins: float = 1.5
) -> np.ndarray:
    """Map a light curve onto a regular grid by nearest-sample assignment.

    A grid point is assigned the value of the closest real sample, but only if
    that sample is within max_gap_bins cadences; otherwise it stays NaN. This
    keeps duty-cycle gaps as gaps. NaN samples in the source (explicit gap
    markers) are excluded before matching.
    """
    out = np.full(grid.shape, np.nan, dtype=float)
    valid = np.isfinite(lc.rate) & np.isfinite(lc.time)
    if not np.any(valid):
        return out
    src_t = lc.time[valid]
    src_r = lc.rate[valid]

    order = np.argsort(src_t)
    src_t, src_r = src_t[order], src_r[order]

    idx = np.searchsorted(src_t, grid)
    idx_left = np.clip(idx - 1, 0, src_t.size - 1)
    idx_right = np.clip(idx, 0, src_t.size - 1)

    dist_left = np.abs(grid - src_t[idx_left])
    dist_right = np.abs(grid - src_t[idx_right])
    use_left = dist_left <= dist_right
    nearest_idx = np.where(use_left, idx_left, idx_right)
    nearest_dist = np.where(use_left, dist_left, dist_right)

    within = nearest_dist <= (max_gap_bins * cadence)
    out[within] = src_r[nearest_idx[within]]
    return out


def align_channels(
    soft: LightCurve,
    hard: LightCurve,
    cadence: float,
    window_utc_unix: tuple[float, float] | None = None,
) -> AlignedPair:
    """Resample soft and hard onto one regular grid over their common span.

    If window_utc_unix is given (start, stop in Unix seconds) the grid is
    restricted to that window, which is how we focus the analysis around a flare.
    """
    soft_valid = soft.time[np.isfinite(soft.rate)]
    hard_valid = hard.time[np.isfinite(hard.rate)]
    if soft_valid.size == 0 or hard_valid.size == 0:
        raise ValueError("Cannot align: one channel has no valid samples")

    lo = max(soft_valid.min(), hard_valid.min())
    hi = min(soft_valid.max(), hard_valid.max())
    if window_utc_unix is not None:
        lo = max(lo, window_utc_unix[0])
        hi = min(hi, window_utc_unix[1])
    if hi <= lo:
        raise ValueError("No temporal overlap between soft and hard channels")

    n = int(np.floor((hi - lo) / cadence)) + 1
    grid = lo + np.arange(n) * cadence

    soft_grid = _resample_to_grid(soft, grid, cadence)
    hard_grid = _resample_to_grid(hard, grid, cadence)

    return AlignedPair(time=grid, soft=soft_grid, hard=hard_grid, cadence=cadence)


def regrid_channel(
    lc: LightCurve,
    cadence: float,
    window_utc_unix: tuple[float, float] | None = None,
) -> LightCurve:
    """Resample one light curve onto a regular grid at `cadence`.

    Used to run the per-band detectors over the whole day (or a window) on a
    regular grid so the rolling windows map cleanly to seconds. Duty-cycle gaps
    are preserved as NaN.
    """
    valid_t = lc.time[np.isfinite(lc.rate)]
    if valid_t.size == 0:
        raise ValueError("Cannot regrid: channel has no valid samples")
    lo = float(valid_t.min())
    hi = float(valid_t.max())
    if window_utc_unix is not None:
        lo = max(lo, window_utc_unix[0])
        hi = min(hi, window_utc_unix[1])
    if hi <= lo:
        raise ValueError("Empty regrid window")
    n = int(np.floor((hi - lo) / cadence)) + 1
    grid = lo + np.arange(n) * cadence
    rate = _resample_to_grid(lc, grid, cadence)
    return LightCurve(time=grid, rate=rate, label=lc.label, instrument=lc.instrument, meta=dict(lc.meta))


def to_log_flux(values: np.ndarray, floor: float | None = None) -> np.ndarray:
    """Return log10 of a non-negative signal, flooring non-positive values.

    Flux spans orders of magnitude, so all plotting and comparison is done in
    log space. NaN gaps are preserved as NaN.
    """
    arr = np.asarray(values, dtype=float)
    finite = arr[np.isfinite(arr) & (arr > 0)]
    if floor is None:
        floor = float(finite.min()) if finite.size else 1e-3
    floored = np.where(arr > 0, arr, floor)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.log10(floored)
    out[~np.isfinite(arr)] = np.nan
    return out
