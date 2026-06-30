"""Detection tests on synthetic injected events.

Builds clean synthetic light curves with known injected flares and checks the
causal band detector recovers them, keeps distinct peaks distinct, and never uses
a future sample (a flag at index i must not change if samples after i change).
"""

from __future__ import annotations

import numpy as np

from arka.detect.band import BandDetectorConfig, detect_band
from arka.detect.causal import causal_rolling_median, causal_moving_average


def _gauss(t, t0, amp, width):
    return amp * np.exp(-0.5 * ((t - t0) / width) ** 2)


def test_causal_moving_average_uses_only_past():
    x = np.arange(10, dtype=float)
    out = causal_moving_average(x, window=3)
    # out[2] = mean(0,1,2) = 1; out[-1] = mean(7,8,9) = 8
    assert out[2] == 1.0
    assert out[-1] == 8.0


def test_rolling_median_ignores_nan():
    x = np.array([1.0, np.nan, 3.0, np.nan, 5.0])
    out = causal_rolling_median(x, window=5)
    assert out[-1] == 3.0  # median of 1,3,5


def test_detect_single_injected_flare():
    cad = 1.0
    t = np.arange(0, 2000, cad)
    rate = 30.0 + _gauss(t, 1000.0, 400.0, 40.0)
    cfg = BandDetectorConfig(
        baseline_seconds=600, scatter_seconds=300, onset_sigma=4.0,
        smooth_seconds=10, min_duration_seconds=30, end_gap_seconds=120,
        min_peak_rate=50.0, min_amplitude=20.0, split_rerise=True,
    )
    res = detect_band(t, rate, cad, cfg, band="soft")
    assert len(res.events) == 1
    ev = res.events[0]
    assert abs(ev.peak_time - 1000.0) < 30.0
    assert ev.peak_rate > 300.0


def test_detect_two_distinct_peaks_not_merged():
    cad = 1.0
    t = np.arange(0, 3000, cad)
    # two well-separated flares returning to baseline in between
    rate = 30.0 + _gauss(t, 800.0, 300.0, 40.0) + _gauss(t, 2000.0, 300.0, 40.0)
    cfg = BandDetectorConfig(
        baseline_seconds=600, scatter_seconds=300, onset_sigma=4.0,
        smooth_seconds=10, min_duration_seconds=30, end_gap_seconds=120,
        min_peak_rate=50.0, min_amplitude=20.0, split_rerise=True,
    )
    res = detect_band(t, rate, cad, cfg, band="soft")
    assert len(res.events) == 2
    peaks = sorted(e.peak_time for e in res.events)
    assert abs(peaks[0] - 800.0) < 40.0
    assert abs(peaks[1] - 2000.0) < 40.0


def test_second_rise_on_decay_is_split():
    cad = 1.0
    t = np.arange(0, 3000, cad)
    # a big flare with a long decay, plus a distinct second rise on the decay
    big = _gauss(t, 800.0, 500.0, 60.0)
    decay = np.where(t > 800, 500.0 * np.exp(-(t - 800) / 500.0), 0.0)
    main = np.maximum(big, decay)
    second = _gauss(t, 1700.0, 200.0, 50.0)
    rate = 30.0 + main + second
    cfg = BandDetectorConfig(
        baseline_seconds=600, scatter_seconds=300, onset_sigma=4.0,
        smooth_seconds=10, min_duration_seconds=30, end_gap_seconds=180,
        min_peak_rate=50.0, min_amplitude=20.0, split_rerise=True,
        min_prominence_frac=0.1,
    )
    res = detect_band(t, rate, cad, cfg, band="soft")
    # the second rise must be recognised as its own flare, not merged.
    assert len(res.events) >= 2


def test_detection_is_causal_no_future_leak():
    """A change strictly after index i must not alter the onset flag at i."""
    cad = 1.0
    t = np.arange(0, 1500, cad)
    rate = 30.0 + _gauss(t, 700.0, 300.0, 40.0)
    cfg = BandDetectorConfig(
        baseline_seconds=400, scatter_seconds=200, onset_sigma=4.0,
        smooth_seconds=10, min_peak_rate=40.0, min_amplitude=15.0,
    )
    res_full = detect_band(t, rate, cad, cfg, band="soft")

    cut = 800  # well after the onset, before the array end
    res_cut = detect_band(t[: cut + 1], rate[: cut + 1], cad, cfg, band="soft")

    # the causal onset flag up to the cut index must be identical whether or not
    # the future samples exist.
    assert np.array_equal(
        res_full.onset_flag[: cut + 1], res_cut.onset_flag[: cut + 1]
    )
