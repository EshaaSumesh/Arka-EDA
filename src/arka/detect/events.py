"""Detected-event container, shared by both band detectors."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DetectedEvent:
    """One detected flare in a single band.

    Times are Unix seconds (UTC). rate is the per-second signal at the relevant
    instant in the band's own units (SoLEXS counts/s or HEL1OS counts/s).
    """

    band: str                 # "soft" or "hard"
    onset_time: float
    peak_time: float
    end_time: float
    peak_rate: float
    onset_rate: float
    baseline_rate: float      # quiescent baseline at onset
    trigger: str = ""         # which detector fired: "threshold", "cusum", "both"
    meta: dict = field(default_factory=dict)

    @property
    def duration_seconds(self) -> float:
        return float(self.end_time - self.onset_time)

    @property
    def rise_seconds(self) -> float:
        return float(self.peak_time - self.onset_time)

    @property
    def amplitude(self) -> float:
        """Peak above the quiescent baseline."""
        return float(self.peak_rate - self.baseline_rate)
