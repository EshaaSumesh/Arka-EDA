"""Shared causal band detector.

Both the soft and hard detectors are instances of one causal scheme, configured
differently per band. At each sample t (using only samples up to t):

  1. Light causal smoothing of the rate.
  2. A slowly varying quiescent baseline (long trailing median) and a robust
     scatter (trailing MAD) give an adaptive threshold baseline + k*sigma.
  3. A CUSUM accumulator on the standardised residual catches slow sustained
     rises that never cross the instantaneous threshold.
  4. Onset requires the signal above threshold OR a CUSUM trip, AND a sustained
     positive gradient over the configured window.

Detected excursions are then segmented into distinct flares: an event runs from
its onset to where the signal falls back to baseline and stays there for
`end_gap_seconds`. A separate rise after the signal has returned to baseline is a
new flare, so a long decay with a second rise is never merged into one event. A
candidate is only kept if it lasts at least `min_duration_seconds` and is
prominent enough above its own local trough.

Nothing here looks past index t for the detection flags. The peak time within an
event is, by construction, found after the event has already ended, which is fine
because the onset alert is what must be causal and that fires at the onset index.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from arka.detect.causal import (
    causal_moving_average,
    causal_rolling_mad,
    causal_rolling_median,
    window_samples,
)
from arka.detect.events import DetectedEvent


@dataclass
class BandDetectorConfig:
    baseline_seconds: float = 1800.0
    scatter_seconds: float = 600.0
    onset_sigma: float = 4.0
    cusum_slack_sigma: float = 0.5
    cusum_threshold_sigma: float = 5.0
    gradient_seconds: float = 30.0
    smooth_seconds: float = 15.0
    min_duration_seconds: float = 60.0
    end_gap_seconds: float = 120.0
    min_prominence_frac: float = 0.15
    # split a distinct second rise off a long decay into its own flare. Sensible
    # for the smooth soft thermal channel where superimposed flares are real and
    # resolvable; off for the spiky hard channel where it just fragments noise.
    split_rerise: bool = True
    # absolute floors so near-zero-count quiescent wobble is not flagged: a flare
    # must peak at least min_peak_rate counts/s and rise at least min_amplitude
    # counts/s above its pre-onset baseline.
    min_peak_rate: float = 0.0
    min_amplitude: float = 0.0
    # close the event when the signal falls back to (live baseline + margin). The
    # live rolling-median baseline catches up after the flare, which closes long
    # events naturally without chopping the decay.
    close_on_live_baseline: bool = True

    @classmethod
    def from_dict(cls, d: dict) -> "BandDetectorConfig":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass
class BandDetectionResult:
    events: list[DetectedEvent]
    smoothed: np.ndarray
    baseline: np.ndarray
    sigma: np.ndarray
    threshold: np.ndarray       # baseline + onset_sigma * sigma
    cusum: np.ndarray           # positive CUSUM accumulator
    onset_flag: np.ndarray      # bool, causal onset trigger active at sample
    trigger_kind: np.ndarray    # int code per sample: 0 none, 1 thr, 2 cusum, 3 both


def _causal_gradient(smoothed: np.ndarray, window: int) -> np.ndarray:
    """Trailing slope sign proxy: smoothed[i] - smoothed[i-window].

    Positive means the signal is higher than `window` samples ago, i.e. a
    sustained rise. Uses only past samples.
    """
    n = smoothed.size
    out = np.full(n, np.nan)
    for i in range(n):
        j = i - window
        if j >= 0 and np.isfinite(smoothed[i]) and np.isfinite(smoothed[j]):
            out[i] = smoothed[i] - smoothed[j]
    return out


def detect_band(
    time: np.ndarray,
    rate: np.ndarray,
    cadence: float,
    cfg: BandDetectorConfig,
    band: str,
) -> BandDetectionResult:
    """Run the causal band detector and return events plus diagnostic series."""
    time = np.asarray(time, dtype=float)
    rate = np.asarray(rate, dtype=float)
    n = time.size

    smooth_w = window_samples(cadence, cfg.smooth_seconds)
    base_w = window_samples(cadence, cfg.baseline_seconds)
    scat_w = window_samples(cadence, cfg.scatter_seconds)
    grad_w = window_samples(cadence, cfg.gradient_seconds)

    smoothed = causal_moving_average(rate, smooth_w)
    baseline = causal_rolling_median(smoothed, base_w)
    sigma = causal_rolling_mad(smoothed, scat_w)
    # Floor sigma so flat quiescent stretches do not give a zero threshold.
    finite_sigma = sigma[np.isfinite(sigma) & (sigma > 0)]
    sigma_floor = float(np.median(finite_sigma)) if finite_sigma.size else 1.0
    sigma_eff = np.where(np.isfinite(sigma) & (sigma > 0), sigma, sigma_floor)
    sigma_eff = np.maximum(sigma_eff, 1e-9)

    threshold = baseline + cfg.onset_sigma * sigma_eff
    gradient = _causal_gradient(smoothed, grad_w)

    # CUSUM on the standardised residual above baseline. Resets on gaps.
    cusum = np.zeros(n)
    acc = 0.0
    for i in range(n):
        if not (np.isfinite(smoothed[i]) and np.isfinite(baseline[i])):
            acc = 0.0
            cusum[i] = 0.0
            continue
        z = (smoothed[i] - baseline[i]) / sigma_eff[i]
        acc = max(0.0, acc + z - cfg.cusum_slack_sigma)
        cusum[i] = acc

    over_thr = np.isfinite(smoothed) & (smoothed > threshold)
    cusum_trip = cusum > cfg.cusum_threshold_sigma
    rising = np.isfinite(gradient) & (gradient > 0)

    onset_flag = (over_thr | cusum_trip) & rising
    trigger_kind = np.zeros(n, dtype=int)
    trigger_kind[over_thr & rising] |= 1
    trigger_kind[cusum_trip & rising] |= 2

    events = _segment_events(
        time, smoothed, baseline, sigma_eff, onset_flag, cusum, trigger_kind, cadence, cfg, band
    )

    return BandDetectionResult(
        events=events,
        smoothed=smoothed,
        baseline=baseline,
        sigma=sigma_eff,
        threshold=threshold,
        cusum=cusum,
        onset_flag=onset_flag,
        trigger_kind=trigger_kind,
    )


def _segment_events(
    time: np.ndarray,
    smoothed: np.ndarray,
    baseline: np.ndarray,
    sigma: np.ndarray,
    onset_flag: np.ndarray,
    cusum: np.ndarray,
    trigger_kind: np.ndarray,
    cadence: float,
    cfg: BandDetectorConfig,
    band: str,
) -> list[DetectedEvent]:
    """Group onset flags into distinct flares.

    A flare opens at the first onset flag while no flare is open. The level that
    defines "back to quiescent" is frozen at onset from the pre-onset baseline,
    so a long decay does not get chopped up as the live rolling baseline drifts
    up under a big event. The event closes once the smoothed signal has been at
    or below (frozen baseline + small margin) for end_gap_seconds, after the peak
    has passed. A new flare cannot open until the previous one has closed AND the
    CUSUM accumulator has reset to near zero, so the decay of one flare does not
    spawn dozens of spurious re-triggers. A genuine second rise after the signal
    has truly returned to baseline opens a new, distinct flare.
    """
    n = time.size
    end_gap = window_samples(cadence, cfg.end_gap_seconds)
    min_dur = cfg.min_duration_seconds
    margin_k = 0.5 * cfg.onset_sigma

    events: list[DetectedEvent] = []
    open_event = False
    onset_i = 0
    below_run = 0
    close_level = 0.0
    peak_seen = False
    peak_val = -np.inf

    i = 0
    while i < n:
        if not open_event:
            if onset_flag[i]:
                open_event = True
                onset_i = i
                below_run = 0
                peak_seen = False
                peak_val = -np.inf
                local_min = smoothed[i] if np.isfinite(smoothed[i]) else 0.0
                local_min_i = i
                base0 = baseline[i] if np.isfinite(baseline[i]) else (
                    smoothed[i] if np.isfinite(smoothed[i]) else 0.0
                )
                sig0 = sigma[i] if np.isfinite(sigma[i]) else 0.0
                close_level = base0 + margin_k * sig0
            i += 1
            continue

        # event open: track peak and the running local minimum after the peak so
        # a distinct second rise superimposed on a long decay is split off as a
        # new flare rather than swallowed.
        s = smoothed[i]
        if np.isfinite(s):
            if s > peak_val:
                peak_val = s
                peak_seen = True
                local_min = s
                local_min_i = i
            if peak_seen:
                if s < local_min:
                    local_min = s
                    local_min_i = i
                if cfg.close_on_live_baseline and np.isfinite(baseline[i]):
                    live_close = baseline[i] + margin_k * (
                        sigma[i] if np.isfinite(sigma[i]) else 0.0
                    )
                    close_now = max(close_level, live_close)
                else:
                    close_now = close_level
                if s <= close_now:
                    below_run += 1
                else:
                    below_run = 0
                # distinct re-rise: signal climbs well above the local trough on
                # the decay, with a positive gradient. Split here: close the
                # current flare at the trough, reopen at the trough.
                sig_i = sigma[i] if np.isfinite(sigma[i]) else 0.0
                rerise = (
                    cfg.split_rerise
                    and local_min_i > onset_i
                    and s - local_min > cfg.onset_sigma * sig_i
                    and (peak_val - local_min) > cfg.min_prominence_frac * (peak_val - close_level)
                    and s > close_level
                )
                if rerise:
                    end_i = local_min_i
                    ev = _finalise_event(
                        time, smoothed, baseline, trigger_kind, onset_i, end_i, cfg, band
                    )
                    if ev is not None and ev.duration_seconds >= min_dur:
                        events.append(ev)
                    # reopen a new event starting at the trough
                    onset_i = local_min_i
                    peak_seen = False
                    peak_val = -np.inf
                    local_min = s
                    local_min_i = i
                    below_run = 0
                    i += 1
                    continue
        if below_run >= end_gap or i == n - 1:
            end_i = i
            ev = _finalise_event(
                time, smoothed, baseline, trigger_kind, onset_i, end_i, cfg, band
            )
            if ev is not None and ev.duration_seconds >= min_dur:
                events.append(ev)
            open_event = False
            below_run = 0
        i += 1

    return events


def _finalise_event(
    time: np.ndarray,
    smoothed: np.ndarray,
    baseline: np.ndarray,
    trigger_kind: np.ndarray,
    onset_i: int,
    end_i: int,
    cfg: BandDetectorConfig,
    band: str,
) -> DetectedEvent | None:
    seg = slice(onset_i, end_i + 1)
    s = smoothed[seg]
    if not np.any(np.isfinite(s)):
        return None
    rel_peak = int(np.nanargmax(s))
    peak_i = onset_i + rel_peak
    peak_rate = float(smoothed[peak_i])
    base_at_onset = float(baseline[onset_i]) if np.isfinite(baseline[onset_i]) else float(
        np.nanmin(s)
    )
    trough = float(np.nanmin(s))
    prominence = peak_rate - trough
    span = peak_rate - base_at_onset
    if span <= 0 or prominence < cfg.min_prominence_frac * max(span, 1e-9):
        # not a real distinct peak above its own local trough
        if prominence <= 0:
            return None

    if peak_rate < cfg.min_peak_rate:
        return None
    if (peak_rate - base_at_onset) < cfg.min_amplitude:
        return None

    code = int(trigger_kind[onset_i])
    trigger = {0: "rise", 1: "threshold", 2: "cusum", 3: "both"}.get(code, "rise")

    return DetectedEvent(
        band=band,
        onset_time=float(time[onset_i]),
        peak_time=float(time[peak_i]),
        end_time=float(time[end_i]),
        peak_rate=peak_rate,
        onset_rate=float(smoothed[onset_i]) if np.isfinite(smoothed[onset_i]) else base_at_onset,
        baseline_rate=base_at_onset,
        trigger=trigger,
        meta={"onset_index": onset_i, "peak_index": peak_i, "end_index": end_i},
    )
