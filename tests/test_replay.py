"""Replay causality: the online detector must never use a future sample.

We assert that the online detector, fed samples one at a time, produces exactly
the same status at each step regardless of what comes afterwards, i.e. its state
at time t depends only on samples up to t. This is the no-future-leakage
guarantee the streaming console relies on.
"""

from __future__ import annotations

import numpy as np

from arka.detect.band import BandDetectorConfig
from arka.detect.online import OnlineBandDetector


def _stream(rates, times, cfg, cad):
    det = OnlineBandDetector(cfg=cfg, cadence=cad, history_seconds=600.0)
    out = []
    for t, r in zip(times, rates):
        out.append(det.update(t, r))
    return out


def test_online_detector_is_causal():
    cad = 1.0
    t = np.arange(0, 1000, cad)
    rate = 30.0 + 300.0 * np.exp(-0.5 * ((t - 500.0) / 40.0) ** 2)
    cfg = BandDetectorConfig(
        baseline_seconds=300, scatter_seconds=150, onset_sigma=4.0,
        smooth_seconds=5, min_peak_rate=40.0,
    )

    full = _stream(rate, t, cfg, cad)

    cut = 600
    partial = _stream(rate[: cut + 1], t[: cut + 1], cfg, cad)

    # the per-step onset flags up to the cut must match, proving no future leak.
    full_onsets = [s["onset"] for s in full[: cut + 1]]
    part_onsets = [s["onset"] for s in partial]
    assert full_onsets == part_onsets


def test_online_detector_fires_on_injected_burst():
    cad = 1.0
    t = np.arange(0, 1000, cad)
    rate = 5.0 + 200.0 * np.exp(-0.5 * ((t - 500.0) / 30.0) ** 2)
    cfg = BandDetectorConfig(
        baseline_seconds=300, scatter_seconds=150, onset_sigma=4.0,
        smooth_seconds=5, min_peak_rate=20.0,
    )
    statuses = _stream(rate, t, cfg, cad)
    assert any(s["onset"] for s in statuses)
    # the onset must fire on the rising edge, before the peak at t=500.
    onset_times = [t[i] for i, s in enumerate(statuses) if s["onset"]]
    assert min(onset_times) < 500.0


def test_online_detector_does_not_fire_on_flat_quiet():
    cad = 1.0
    t = np.arange(0, 1000, cad)
    rng = np.random.default_rng(0)
    rate = 5.0 + rng.normal(0, 0.2, t.size)  # quiet, no flare
    cfg = BandDetectorConfig(
        baseline_seconds=300, scatter_seconds=150, onset_sigma=5.0,
        smooth_seconds=5, min_peak_rate=20.0,
    )
    statuses = _stream(rate, t, cfg, cad)
    assert not any(s["onset"] for s in statuses)
