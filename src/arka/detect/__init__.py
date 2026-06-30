"""Per-band causal onset and flare detection.

Two detectors, one per band, both strictly causal: every decision at time t uses
only samples up to and including t, never future samples. The soft (SoLEXS)
detector tracks a slow quiescent baseline and combines an adaptive threshold with
a CUSUM change detector so faint B/C rises are caught beside strong ones. The
hard (HEL1OS) detector is tuned to the spikier impulsive signal and to the
duty-cycle gaps in HEL1OS.
"""

from arka.detect.causal import (
    causal_moving_average,
    causal_rolling_median,
    causal_rolling_mad,
)
from arka.detect.events import DetectedEvent
from arka.detect.soft import detect_soft_events
from arka.detect.hard import detect_hard_events
from arka.detect.band import BandDetectorConfig
from arka.detect.online import OnlineBandDetector, OnlineState

__all__ = [
    "causal_moving_average",
    "causal_rolling_median",
    "causal_rolling_mad",
    "DetectedEvent",
    "detect_soft_events",
    "detect_hard_events",
    "BandDetectorConfig",
    "OnlineBandDetector",
    "OnlineState",
]
