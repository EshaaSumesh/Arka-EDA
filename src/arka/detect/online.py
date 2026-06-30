"""Online causal onset detector for streaming replay.

This is the streaming counterpart of the batch band detector. It is fed one
sample at a time and maintains a trailing ring buffer of the last `history`
seconds, so a decision at the current sample uses only past and present samples,
never future ones. It reports the moment an onset fires and tracks whether the
event has peaked (a peak is only confirmed once the signal has fallen a set
fraction below the running maximum, which by definition can only be known at or
after the peak, not before).

The replay console uses one of these per band: the hard one fires the amber
early warning, the soft one confirms and locks the entry at its peak.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from arka.detect.band import BandDetectorConfig


@dataclass
class OnlineState:
    onset_active: bool = False
    onset_time: float | None = None
    peak_time: float | None = None
    peak_rate: float = -np.inf
    confirmed_peak: bool = False
    cusum: float = 0.0


@dataclass
class OnlineBandDetector:
    """Streaming causal detector for one band."""

    cfg: BandDetectorConfig
    cadence: float
    history_seconds: float = 3600.0
    _buf_t: deque = field(default_factory=deque)
    _buf_r: deque = field(default_factory=deque)
    state: OnlineState = field(default_factory=OnlineState)

    def _maxlen(self) -> int:
        return max(2, int(round(self.history_seconds / self.cadence)))

    def update(self, t: float, r: float) -> dict:
        """Push one sample and return the current detection status.

        Returns a dict with keys: onset (bool, fired this step), onset_active,
        peaked (bool, peak confirmed this step), baseline, sigma, smoothed.
        """
        maxlen = self._maxlen()
        self._buf_t.append(float(t))
        self._buf_r.append(float(r))
        while len(self._buf_t) > maxlen:
            self._buf_t.popleft()
            self._buf_r.popleft()

        arr = np.array(self._buf_r, dtype=float)
        finite = arr[np.isfinite(arr)]
        result = {
            "onset": False,
            "onset_active": self.state.onset_active,
            "peaked": False,
            "baseline": np.nan,
            "sigma": np.nan,
            "smoothed": np.nan,
        }
        if finite.size < 3:
            return result

        # trailing windows (in samples) clipped to what we have
        base_w = max(1, int(round(self.cfg.baseline_seconds / self.cadence)))
        scat_w = max(1, int(round(self.cfg.scatter_seconds / self.cadence)))
        smooth_w = max(1, int(round(self.cfg.smooth_seconds / self.cadence)))

        sm = float(np.nanmean(arr[-smooth_w:])) if np.any(np.isfinite(arr[-smooth_w:])) else np.nan
        base_seg = arr[-base_w:]
        base_seg = base_seg[np.isfinite(base_seg)]
        baseline = float(np.median(base_seg)) if base_seg.size else np.nan
        scat_seg = arr[-scat_w:]
        scat_seg = scat_seg[np.isfinite(scat_seg)]
        if scat_seg.size >= 2:
            med = np.median(scat_seg)
            sigma = 1.4826 * float(np.median(np.abs(scat_seg - med)))
        else:
            sigma = np.nan
        if not np.isfinite(sigma) or sigma <= 0:
            sigma = max(1e-9, 0.05 * abs(baseline) if np.isfinite(baseline) else 1.0)

        result.update(baseline=baseline, sigma=sigma, smoothed=sm)

        if not (np.isfinite(sm) and np.isfinite(baseline)):
            self.state.cusum = 0.0
            return result

        z = (sm - baseline) / sigma
        self.state.cusum = max(0.0, self.state.cusum + z - self.cfg.cusum_slack_sigma)

        # gradient over the gradient window using only past samples
        grad_w = max(1, int(round(self.cfg.gradient_seconds / self.cadence)))
        rising = False
        if len(self._buf_r) > grad_w:
            prev = arr[-grad_w - 1]
            if np.isfinite(prev) and np.isfinite(sm):
                rising = sm > prev

        over_thr = sm > baseline + self.cfg.onset_sigma * sigma
        cusum_trip = self.state.cusum > self.cfg.cusum_threshold_sigma
        above_floor = sm >= self.cfg.min_peak_rate

        if not self.state.onset_active:
            if (over_thr or cusum_trip) and rising and above_floor:
                self.state.onset_active = True
                self.state.onset_time = t
                self.state.peak_rate = sm
                self.state.peak_time = t
                self.state.confirmed_peak = False
                result["onset"] = True
                result["onset_active"] = True
        else:
            if sm > self.state.peak_rate:
                self.state.peak_rate = sm
                self.state.peak_time = t
            # confirm the peak once the signal falls a clear fraction below the
            # running maximum (only knowable at/after the peak).
            close_level = baseline + 0.5 * self.cfg.onset_sigma * sigma
            if (
                not self.state.confirmed_peak
                and self.state.peak_rate > 0
                and sm < 0.7 * self.state.peak_rate
            ):
                self.state.confirmed_peak = True
                result["peaked"] = True
            # close the event when back to quiescent
            if sm <= close_level and self.state.confirmed_peak:
                self.state.onset_active = False
            result["onset_active"] = self.state.onset_active
        return result
