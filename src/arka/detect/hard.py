"""Hard-channel (HEL1OS) onset detection.

The hard non-thermal signal is spiky and impulsive, short rise, frequent
duty-cycle gaps. The detector uses shorter baseline and scatter windows than the
soft channel and a higher CUSUM threshold so detector spikes do not trip it, and
it relies on the gap-aware causal statistics (CUSUM resets across NaN gaps) so a
duty-cycle break is not read as an onset. Causal throughout.
"""

from __future__ import annotations

import numpy as np

from arka.detect.band import BandDetectionResult, BandDetectorConfig, detect_band
from arka.timeseries import LightCurve


def detect_hard_events(
    lc: LightCurve,
    cadence: float,
    cfg: dict | BandDetectorConfig | None = None,
) -> BandDetectionResult:
    """Detect hard-band impulsive bursts on a (gridded) HEL1OS light curve."""
    if cfg is None:
        cfg = BandDetectorConfig(
            baseline_seconds=600.0,
            scatter_seconds=300.0,
            onset_sigma=4.0,
            cusum_threshold_sigma=6.0,
            gradient_seconds=10.0,
            smooth_seconds=5.0,
            min_duration_seconds=20.0,
            end_gap_seconds=60.0,
            min_prominence_frac=0.2,
        )
    elif isinstance(cfg, dict):
        cfg = BandDetectorConfig.from_dict(cfg)
    return detect_band(np.asarray(lc.time), np.asarray(lc.rate), cadence, cfg, band="hard")
