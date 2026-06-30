"""Deterministic Neupert-driven early peak and class forecast.

The Neupert effect says the soft flux tracks the running time-integral of the
hard flux. So from the early impulsive hard rise we can project, ahead of the
actual soft peak:

  - the soft peak TIME: the soft channel peaks roughly when the hard flux has
    decayed back toward baseline and the integral plateaus. We estimate it by
    extrapolating the hard burst's decay from the rise seen so far.
  - the soft peak MAGNITUDE: proportional to the total integrated hard flux. We
    scale the projected total integral by the soft-to-integral ratio measured on
    the rise so far.
  - a GOES-equivalent CLASS from the projected soft peak, forward-modelled with
    uncertainty (see classmap).

Everything is causal: the forecast at decision time t uses only samples up to t.
The forecast is gated on the per-event Neupert-consistency value measured on the
rise so far; below the floor it degrades to low confidence rather than emitting a
confident wrong answer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from arka.forecast.classmap import GoesEquivalentClass, soft_peak_to_goes_equivalent
from arka.neupert import cumulative_integral


@dataclass
class DeterministicForecast:
    decision_time: float                 # Unix s, "now" when the forecast is made
    forecast_soft_peak_time: float       # Unix s, projected
    forecast_soft_peak_rate: float       # counts/s, projected
    lead_time_seconds: float             # projected peak minus decision time
    goes_equivalent: GoesEquivalentClass
    consistency_so_far: float            # Neupert consistency on the rise to date
    confidence: str                      # "high" or "low"
    notes: str = ""

    @property
    def lead_time_minutes(self) -> float:
        return self.lead_time_seconds / 60.0


def _consistency_so_far(
    time: np.ndarray, soft: np.ndarray, hard: np.ndarray
) -> float:
    integ = cumulative_integral(time, hard)
    both = np.isfinite(soft) & np.isfinite(integ)
    if both.sum() >= 3 and np.std(soft[both]) > 0 and np.std(integ[both]) > 0:
        return float(np.corrcoef(soft[both], integ[both])[0, 1])
    return float("nan")


def forecast_from_hard_rise(
    time: np.ndarray,
    soft: np.ndarray,
    hard: np.ndarray,
    decision_index: int,
    cadence: float,
    class_calib_log: tuple[float, float],
    consistency_floor: float = 0.6,
    class_sigma_dex: float = 0.5,
    hard_decay_factor: float = 3.0,
    onset_index: int | None = None,
) -> DeterministicForecast:
    """Project the soft peak and class from the hard rise seen up to decision_index.

    Only samples time[:decision_index+1] are used (causal). The Neupert scaling
    and the rise duration are measured from onset_index (the detected hard
    onset) so pre-flare quiescent data does not dilute them; if onset_index is
    None the whole prefix is used. The projection:
      - fit the soft-to-integral ratio on the rise so far (Neupert scaling),
      - project the remaining hard flux as a decay comparable to the rise so far,
        giving a projected total integral,
      - soft peak rate = ratio * projected total integral,
      - soft peak time = decision time + hard_decay_factor * rise duration so far.
    """
    i = decision_index
    j = 0 if onset_index is None else max(0, min(onset_index, i))
    t_now = float(time[i])
    # event-relative slice for scaling and consistency, full causal prefix for
    # the integral baseline.
    t_seen = time[j : i + 1]
    s_seen = soft[j : i + 1]
    h_seen = hard[j : i + 1]

    integ_seen = cumulative_integral(t_seen, h_seen)
    integ_now = float(integ_seen[-1])

    # Neupert scaling: soft rise above its onset level ~ ratio * integral.
    s0 = float(s_seen[0]) if s_seen.size and np.isfinite(s_seen[0]) else 0.0
    s_rise = s_seen - s0
    both = np.isfinite(s_rise) & np.isfinite(integ_seen) & (integ_seen > 0)
    if both.sum() >= 2 and integ_now > 0:
        ratio = float(np.sum(s_rise[both] * integ_seen[both]) / np.sum(integ_seen[both] ** 2))
    else:
        ratio = float("nan")

    # rise duration so far: from onset to now.
    rise_dur = max(cadence, t_now - float(time[j]))

    # project the remaining hard integral. While the hard channel is still
    # rising, more flux is coming, so the total integral will exceed what we have
    # so far. Once the hard channel has turned over, most of the area is already
    # in, so the projected total is close to the current integral. This stops the
    # forecast magnitude from inflating after the hard peak has passed.
    # robust turnover test: the recent hard level (trailing ~30 s) has fallen
    # well below the maximum hard level seen during this event.
    h_finite = h_seen[np.isfinite(h_seen)]
    hard_turned_over = False
    if h_finite.size >= 5:
        recent = np.nanmean(h_seen[-30:][np.isfinite(h_seen[-30:])]) if np.any(
            np.isfinite(h_seen[-30:])
        ) else np.nan
        hmax = float(np.nanmax(h_finite))
        if np.isfinite(recent) and hmax > 0 and recent < 0.6 * hmax:
            hard_turned_over = True
    if hard_turned_over:
        projected_total_integral = integ_now * 1.1
    else:
        projected_total_integral = integ_now * (1.0 + min(hard_decay_factor, 3.0) * 0.5)

    cur_soft_max = float(np.nanmax(s_seen)) if np.any(np.isfinite(s_seen)) else float("nan")
    if np.isfinite(ratio) and ratio > 0:
        forecast_peak_rate = s0 + ratio * projected_total_integral
    else:
        # a non-positive Neupert scaling is unphysical for a rising flare; fall
        # back to the soft level seen so far and flag low confidence downstream.
        forecast_peak_rate = cur_soft_max
    # the projected peak can never be below what we have already observed.
    if np.isfinite(cur_soft_max):
        forecast_peak_rate = max(forecast_peak_rate, cur_soft_max)

    # soft peaks after the hard burst has largely decayed (the integral
    # plateaus). While the hard channel is still rising we project the remaining
    # time to the soft peak as roughly the rise duration so far again; once the
    # hard channel has turned over, the soft peak is imminent. We detect the
    # turnover from the trailing hard gradient.
    if hard_turned_over:
        remaining = 0.3 * rise_dur
    else:
        remaining = rise_dur
    forecast_peak_time = t_now + remaining
    lead = forecast_peak_time - t_now

    consistency = _consistency_so_far(t_seen, s_seen, h_seen)

    slope, intercept = class_calib_log
    goes = soft_peak_to_goes_equivalent(
        forecast_peak_rate, slope, intercept, sigma_dex=class_sigma_dex
    )

    if not np.isfinite(consistency) or consistency < consistency_floor:
        confidence = "low"
        # widen the class uncertainty when Neupert is not holding so far.
        goes = soft_peak_to_goes_equivalent(
            forecast_peak_rate, slope, intercept, sigma_dex=class_sigma_dex * 2.0
        )
        notes = (
            "Neupert consistency on the rise so far is below the floor; forecast "
            "degraded to low confidence with widened class uncertainty."
        )
    else:
        confidence = "high"
        notes = "Neupert consistency on the rise so far supports the forecast."

    return DeterministicForecast(
        decision_time=t_now,
        forecast_soft_peak_time=forecast_peak_time,
        forecast_soft_peak_rate=forecast_peak_rate,
        lead_time_seconds=lead,
        goes_equivalent=goes,
        consistency_so_far=consistency,
        confidence=confidence,
        notes=notes,
    )
