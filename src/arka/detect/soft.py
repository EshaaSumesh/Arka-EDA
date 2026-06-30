"""Soft-channel (SoLEXS) onset and flare detection.

The soft thermal signal varies slowly and decays over minutes. We track a long
quiescent baseline, an adaptive threshold and a CUSUM change detector so faint
B/C rises are caught alongside strong M/X events, and we keep distinct soft peaks
as distinct flares rather than merging a long decay with a later rise. Causal:
each decision uses only past and present samples.
"""

from __future__ import annotations

import numpy as np

from arka.detect.band import BandDetectionResult, BandDetectorConfig, detect_band
from arka.timeseries import LightCurve


def detect_soft_events(
    lc: LightCurve,
    cadence: float,
    cfg: dict | BandDetectorConfig | None = None,
) -> BandDetectionResult:
    """Detect soft-band flares on a (gridded) SoLEXS light curve.

    `lc.time` must be regularly spaced at `cadence` for the rolling windows to map
    cleanly to seconds; use the aligned grid or a resampled series.
    """
    if cfg is None:
        cfg = BandDetectorConfig()
    elif isinstance(cfg, dict):
        cfg = BandDetectorConfig.from_dict(cfg)
    return detect_band(np.asarray(lc.time), np.asarray(lc.rate), cadence, cfg, band="soft")
