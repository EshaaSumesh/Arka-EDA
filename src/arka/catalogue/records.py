"""Catalogue record types and their serialisation to flat dicts.

Times are stored both as Unix seconds (machine) and ISO UTC strings (human). All
class fields are explicitly forward-modelled GOES-equivalent estimates with
uncertainty, never direct measurements: SoLEXS and HEL1OS do not cover the GOES
1 to 8 Angstrom band.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone


def _iso(unix_s: float | None) -> str:
    if unix_s is None:
        return ""
    return datetime.fromtimestamp(float(unix_s), tz=timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


@dataclass
class SoftRecord:
    """One soft (SoLEXS) flare."""

    event_id: str
    onset_time: float
    peak_time: float
    end_time: float
    peak_rate: float            # counts/s, not calibrated flux
    onset_rate: float
    baseline_rate: float
    duration_seconds: float
    rise_seconds: float
    trigger: str

    def to_flat(self) -> dict:
        return {
            "event_id": self.event_id,
            "band": "soft",
            "onset_utc": _iso(self.onset_time),
            "peak_utc": _iso(self.peak_time),
            "end_utc": _iso(self.end_time),
            "onset_unix": round(self.onset_time, 3),
            "peak_unix": round(self.peak_time, 3),
            "end_unix": round(self.end_time, 3),
            "peak_rate_cps": round(self.peak_rate, 3),
            "baseline_rate_cps": round(self.baseline_rate, 3),
            "amplitude_cps": round(self.peak_rate - self.baseline_rate, 3),
            "duration_s": round(self.duration_seconds, 1),
            "rise_s": round(self.rise_seconds, 1),
            "trigger": self.trigger,
        }


@dataclass
class HardRecord:
    """One hard (HEL1OS) impulsive event."""

    event_id: str
    onset_time: float
    peak_time: float
    end_time: float
    peak_rate: float            # counts/s
    onset_rate: float
    baseline_rate: float
    duration_seconds: float
    rise_seconds: float
    trigger: str

    def to_flat(self) -> dict:
        return {
            "event_id": self.event_id,
            "band": "hard",
            "onset_utc": _iso(self.onset_time),
            "peak_utc": _iso(self.peak_time),
            "end_utc": _iso(self.end_time),
            "onset_unix": round(self.onset_time, 3),
            "peak_unix": round(self.peak_time, 3),
            "end_unix": round(self.end_time, 3),
            "peak_rate_cps": round(self.peak_rate, 3),
            "baseline_rate_cps": round(self.baseline_rate, 3),
            "amplitude_cps": round(self.peak_rate - self.baseline_rate, 3),
            "duration_s": round(self.duration_seconds, 1),
            "rise_s": round(self.rise_seconds, 1),
            "trigger": self.trigger,
        }


@dataclass
class CombinedRecord:
    """A soft event with its associated hard event (either side may be absent)."""

    event_id: str
    soft_id: str | None
    hard_id: str | None
    # core timing
    hard_onset_time: float | None
    soft_onset_time: float | None
    soft_peak_time: float | None
    # impulsive-to-gradual delay: soft peak minus hard onset (positive => hard
    # leads, the Neupert lead we forecast against).
    impulsive_to_gradual_delay_s: float | None
    # early hard-band activity in the first window of the hard rise.
    early_hard_mean_cps: float | None
    early_hard_rise_rate_cps_per_s: float | None
    # per-event Neupert consistency (correlation of integrated hard vs soft rise)
    neupert_consistency: float | None
    soft_peak_rate: float | None
    hard_peak_rate: float | None
    association: str = "unmatched"   # "matched", "soft-only", "hard-only"
    notes: str = ""
    meta: dict = field(default_factory=dict)

    def to_flat(self) -> dict:
        def r(x, n=3):
            return round(float(x), n) if x is not None else ""
        return {
            "event_id": self.event_id,
            "association": self.association,
            "soft_id": self.soft_id or "",
            "hard_id": self.hard_id or "",
            "hard_onset_utc": _iso(self.hard_onset_time),
            "soft_onset_utc": _iso(self.soft_onset_time),
            "soft_peak_utc": _iso(self.soft_peak_time),
            "impulsive_to_gradual_delay_s": r(self.impulsive_to_gradual_delay_s, 1),
            "impulsive_to_gradual_delay_min": r(
                None if self.impulsive_to_gradual_delay_s is None
                else self.impulsive_to_gradual_delay_s / 60.0, 2
            ),
            "early_hard_mean_cps": r(self.early_hard_mean_cps),
            "early_hard_rise_rate_cps_per_s": r(self.early_hard_rise_rate_cps_per_s, 4),
            "neupert_consistency": r(self.neupert_consistency),
            "soft_peak_rate_cps": r(self.soft_peak_rate),
            "hard_peak_rate_cps": r(self.hard_peak_rate),
            "notes": self.notes,
        }
