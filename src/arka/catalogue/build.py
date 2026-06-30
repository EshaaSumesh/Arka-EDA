"""Build the soft, hard and combined catalogues from detected events.

The soft and hard catalogues are direct projections of the per-band detections.
The association layer matches a hard event to a soft event when the hard onset
falls in a configurable window around the soft onset (hard usually leads), then
computes the combined-record columns: the impulsive-to-gradual delay, the early
hard-band activity over the first window of the hard rise, and a per-event
Neupert-consistency value from the integrated hard flux against the soft rise.
"""

from __future__ import annotations

import numpy as np

from arka.catalogue.records import CombinedRecord, HardRecord, SoftRecord
from arka.detect.events import DetectedEvent
from arka.neupert import cumulative_integral


def build_soft_catalogue(events: list[DetectedEvent], label: str = "S") -> list[SoftRecord]:
    out: list[SoftRecord] = []
    for k, e in enumerate(sorted(events, key=lambda x: x.onset_time)):
        out.append(
            SoftRecord(
                event_id=f"{label}{k:03d}",
                onset_time=e.onset_time,
                peak_time=e.peak_time,
                end_time=e.end_time,
                peak_rate=e.peak_rate,
                onset_rate=e.onset_rate,
                baseline_rate=e.baseline_rate,
                duration_seconds=e.duration_seconds,
                rise_seconds=e.rise_seconds,
                trigger=e.trigger,
            )
        )
    return out


def build_hard_catalogue(events: list[DetectedEvent], label: str = "H") -> list[HardRecord]:
    out: list[HardRecord] = []
    for k, e in enumerate(sorted(events, key=lambda x: x.onset_time)):
        out.append(
            HardRecord(
                event_id=f"{label}{k:03d}",
                onset_time=e.onset_time,
                peak_time=e.peak_time,
                end_time=e.end_time,
                peak_rate=e.peak_rate,
                onset_rate=e.onset_rate,
                baseline_rate=e.baseline_rate,
                duration_seconds=e.duration_seconds,
                rise_seconds=e.rise_seconds,
                trigger=e.trigger,
            )
        )
    return out


def _early_hard_activity(
    time: np.ndarray,
    hard: np.ndarray,
    hard_onset_t: float,
    window_s: float,
) -> tuple[float | None, float | None]:
    """Mean hard rate and a linear rise rate over the first window of the rise."""
    mask = (time >= hard_onset_t) & (time <= hard_onset_t + window_s) & np.isfinite(hard)
    if mask.sum() < 2:
        return None, None
    t = time[mask]
    r = hard[mask]
    mean = float(np.mean(r))
    # slope from a least-squares line, counts/s per second.
    t0 = t - t[0]
    if np.ptp(t0) > 0:
        slope = float(np.polyfit(t0, r, 1)[0])
    else:
        slope = None
    return mean, slope


def _neupert_consistency(
    time: np.ndarray,
    soft: np.ndarray,
    hard: np.ndarray,
    onset_t: float,
    soft_peak_t: float,
) -> float | None:
    """Correlation of the causal integrated hard flux with the soft rise.

    Measured per event over [onset, soft peak]. Reuses the causal cumulative
    integral so no future sample leaks in.
    """
    integ = cumulative_integral(time, hard)
    mask = (time >= onset_t) & (time <= soft_peak_t)
    s = soft[mask]
    h = integ[mask]
    both = np.isfinite(s) & np.isfinite(h)
    if both.sum() >= 3 and np.std(s[both]) > 0 and np.std(h[both]) > 0:
        return float(np.corrcoef(s[both], h[both])[0, 1])
    return None


def associate(
    soft_cat: list[SoftRecord],
    hard_cat: list[HardRecord],
    time: np.ndarray,
    soft: np.ndarray,
    hard: np.ndarray,
    hard_before_soft_s: float = 600.0,
    soft_before_hard_s: float = 180.0,
    early_hard_window_s: float = 120.0,
    label: str = "C",
) -> list[CombinedRecord]:
    """Link soft and hard events in time into combined records.

    A hard event matches a soft event when its onset lies between
    (soft_onset - hard_before_soft_s) and (soft_onset + soft_before_hard_s); the
    asymmetry encodes that the hard impulsive rise usually leads. Each hard event
    is matched to at most one soft event (its nearest eligible soft onset), and
    each soft event takes the earliest eligible hard event. Unmatched events on
    either side are still emitted as soft-only / hard-only combined records, so
    nothing is dropped.
    """
    time = np.asarray(time, dtype=float)
    soft = np.asarray(soft, dtype=float)
    hard = np.asarray(hard, dtype=float)

    used_hard: set[int] = set()
    combined: list[CombinedRecord] = []

    for si, s in enumerate(soft_cat):
        lo = s.onset_time - hard_before_soft_s
        hi = s.onset_time + soft_before_hard_s
        best_hi = None
        best_dt = None
        for hi_idx, h in enumerate(hard_cat):
            if hi_idx in used_hard:
                continue
            if lo <= h.onset_time <= hi:
                dt = abs(h.onset_time - s.onset_time)
                if best_dt is None or dt < best_dt:
                    best_dt = dt
                    best_hi = hi_idx
        if best_hi is not None:
            used_hard.add(best_hi)
            h = hard_cat[best_hi]
            mean_e, rise_e = _early_hard_activity(
                time, hard, h.onset_time, early_hard_window_s
            )
            cons = _neupert_consistency(
                time, soft, hard, min(h.onset_time, s.onset_time), s.peak_time
            )
            delay = s.peak_time - h.onset_time
            combined.append(
                CombinedRecord(
                    event_id=f"{label}{len(combined):03d}",
                    soft_id=s.event_id,
                    hard_id=h.event_id,
                    hard_onset_time=h.onset_time,
                    soft_onset_time=s.onset_time,
                    soft_peak_time=s.peak_time,
                    impulsive_to_gradual_delay_s=delay,
                    early_hard_mean_cps=mean_e,
                    early_hard_rise_rate_cps_per_s=rise_e,
                    neupert_consistency=cons,
                    soft_peak_rate=s.peak_rate,
                    hard_peak_rate=h.peak_rate,
                    association="matched",
                    notes="hard leads soft" if delay > 0 else "hard does not lead soft",
                )
            )
        else:
            combined.append(
                CombinedRecord(
                    event_id=f"{label}{len(combined):03d}",
                    soft_id=s.event_id,
                    hard_id=None,
                    hard_onset_time=None,
                    soft_onset_time=s.onset_time,
                    soft_peak_time=s.peak_time,
                    impulsive_to_gradual_delay_s=None,
                    early_hard_mean_cps=None,
                    early_hard_rise_rate_cps_per_s=None,
                    neupert_consistency=None,
                    soft_peak_rate=s.peak_rate,
                    hard_peak_rate=None,
                    association="soft-only",
                    notes="no associated hard event (HEL1OS duty cycle or faint impulsive phase)",
                )
            )

    # remaining unmatched hard events
    for hi_idx, h in enumerate(hard_cat):
        if hi_idx in used_hard:
            continue
        mean_e, rise_e = _early_hard_activity(
            time, hard, h.onset_time, early_hard_window_s
        )
        combined.append(
            CombinedRecord(
                event_id=f"{label}{len(combined):03d}",
                soft_id=None,
                hard_id=h.event_id,
                hard_onset_time=h.onset_time,
                soft_onset_time=None,
                soft_peak_time=None,
                impulsive_to_gradual_delay_s=None,
                early_hard_mean_cps=mean_e,
                early_hard_rise_rate_cps_per_s=rise_e,
                neupert_consistency=None,
                soft_peak_rate=None,
                hard_peak_rate=h.peak_rate,
                association="hard-only",
                notes="no associated soft event",
            )
        )

    combined.sort(
        key=lambda c: (
            c.soft_onset_time
            if c.soft_onset_time is not None
            else (c.hard_onset_time if c.hard_onset_time is not None else 0.0)
        )
    )
    # reassign ids in time order
    for k, c in enumerate(combined):
        c.event_id = f"{label}{k:03d}"
    return combined
