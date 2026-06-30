"""Shared light-curve container and time helpers.

Everything in the pipeline is reduced to a LightCurve in Unix seconds (UTC),
so soft and hard channels are directly comparable regardless of the native time
format each instrument stores (SoLEXS uses Unix seconds, HEL1OS uses MJD).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# MJD epoch as a Unix offset. MJD 40587 == 1970-01-01T00:00:00 UTC.
MJD_UNIX_EPOCH_DAYS = 40587.0
SECONDS_PER_DAY = 86400.0


def mjd_to_unix(mjd: np.ndarray | float) -> np.ndarray | float:
    """Convert Modified Julian Date to Unix seconds (UTC)."""
    return (np.asarray(mjd, dtype=float) - MJD_UNIX_EPOCH_DAYS) * SECONDS_PER_DAY


def unix_to_mjd(unix_s: np.ndarray | float) -> np.ndarray | float:
    """Convert Unix seconds (UTC) to Modified Julian Date."""
    return np.asarray(unix_s, dtype=float) / SECONDS_PER_DAY + MJD_UNIX_EPOCH_DAYS


@dataclass
class LightCurve:
    """A single channel light curve on a monotonically increasing time axis.

    time is Unix seconds (UTC). rate is the per-second signal (counts/s).
    mask marks samples that are real data; gaps introduced when merging
    discontinuous windows are stored as NaN in rate with mask False, so we never
    silently interpolate across a duty-cycle gap.
    """

    time: np.ndarray
    rate: np.ndarray
    label: str = ""
    instrument: str = ""
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.time = np.asarray(self.time, dtype=float)
        self.rate = np.asarray(self.rate, dtype=float)
        if self.time.shape != self.rate.shape:
            raise ValueError(
                f"time and rate shape mismatch: {self.time.shape} vs {self.rate.shape}"
            )
        order = np.argsort(self.time)
        self.time = self.time[order]
        self.rate = self.rate[order]

    @property
    def n(self) -> int:
        return int(self.time.size)

    @property
    def valid(self) -> np.ndarray:
        """Boolean mask of finite samples."""
        return np.isfinite(self.rate)

    def time_span_seconds(self) -> float:
        if self.n == 0:
            return 0.0
        return float(self.time[-1] - self.time[0])
