"""Fast unit tests for the Arka EDA pipeline.

These run on small in-memory fixtures and a tiny synthetic FITS file, so the
whole suite finishes in well under a second and needs no PRADAN data.
"""

from __future__ import annotations

import numpy as np
import pytest

from arka.io.solexs import apply_gti
from arka.neupert import analyse_neupert, cumulative_integral
from arka.preprocess.align import AlignedPair, align_channels, to_log_flux
from arka.timeseries import LightCurve, mjd_to_unix, unix_to_mjd


def test_mjd_unix_round_trip():
    mjd = 60352.5
    assert unix_to_mjd(mjd_to_unix(mjd)) == pytest.approx(mjd, rel=0, abs=1e-9)
    # MJD 40587 is the Unix epoch.
    assert mjd_to_unix(40587.0) == pytest.approx(0.0, abs=1e-6)


def test_lightcurve_sorts_by_time():
    lc = LightCurve(time=np.array([3.0, 1.0, 2.0]), rate=np.array([30.0, 10.0, 20.0]))
    assert np.array_equal(lc.time, [1.0, 2.0, 3.0])
    assert np.array_equal(lc.rate, [10.0, 20.0, 30.0])


def test_apply_gti_drops_outside_intervals():
    time = np.arange(0, 10, dtype=float)
    rate = np.ones_like(time)
    gti = np.array([[2.0, 4.0], [7.0, 8.0]])
    t_kept, r_kept = apply_gti(time, rate, gti)
    assert set(t_kept.tolist()) == {2.0, 3.0, 4.0, 7.0, 8.0}
    assert r_kept.size == t_kept.size


def test_resample_alignment_shares_one_grid():
    # soft at 1 Hz, hard at irregular times; both must land on the same grid.
    soft = LightCurve(time=np.arange(0, 100, 1.0), rate=np.linspace(1, 2, 100))
    hard = LightCurve(time=np.arange(0, 100, 2.0), rate=np.linspace(1, 3, 50))
    pair = align_channels(soft, hard, cadence=1.0)
    assert pair.soft.shape == pair.hard.shape == pair.time.shape
    # grid is regular at the requested cadence
    assert np.allclose(np.diff(pair.time), 1.0)


def test_resample_keeps_gaps_as_nan():
    # A hard channel with a real gap from 40 to 60 s should not be filled.
    t = np.concatenate([np.arange(0, 40, 1.0), np.arange(60, 100, 1.0)])
    r = np.ones_like(t)
    hard = LightCurve(time=t, rate=r)
    soft = LightCurve(time=np.arange(0, 100, 1.0), rate=np.ones(100))
    pair = align_channels(soft, hard, cadence=1.0)
    gap_region = (pair.time > 45) & (pair.time < 55)
    assert np.all(np.isnan(pair.hard[gap_region]))


def test_cumulative_integral_is_causal_and_monotonic():
    t = np.arange(0, 10, 1.0)
    r = np.ones_like(t)
    integ = cumulative_integral(t, r)
    # trapezoidal integral of a constant 1 over [0, k] is k
    assert integ[-1] == pytest.approx(9.0, abs=1e-9)
    assert np.all(np.diff(integ) >= -1e-12)  # monotonic non-decreasing


def test_to_log_flux_preserves_nan():
    x = np.array([10.0, np.nan, 100.0])
    out = to_log_flux(x)
    assert np.isnan(out[1])
    assert out[0] == pytest.approx(1.0)
    assert out[2] == pytest.approx(2.0)


def _synthetic_pair(lead_seconds: float, cadence: float = 1.0) -> AlignedPair:
    """Hard burst peaks, soft (its running integral) peaks lead_seconds later."""
    t = np.arange(0, 1200, cadence)
    hard_peak_t = 300.0
    hard = np.exp(-0.5 * ((t - hard_peak_t) / 40.0) ** 2)
    # Soft as the running integral of hard, which lags, plus a slow decay so it
    # peaks after the hard burst by roughly lead_seconds.
    soft = np.cumsum(hard) * cadence
    decay = np.exp(-(t - (hard_peak_t + lead_seconds)) / 300.0)
    decay[t < hard_peak_t + lead_seconds] = 1.0
    soft = soft * decay
    return AlignedPair(time=t, soft=soft, hard=hard, cadence=cadence)


def test_lead_time_recovery_on_synthetic_offset():
    target_lead = 180.0  # 3 minutes
    pair = _synthetic_pair(target_lead)
    result = analyse_neupert(pair, smooth_seconds=5)
    assert result.lead_time_seconds > 0  # hard leads soft
    assert result.lead_time_seconds == pytest.approx(target_lead, abs=60.0)
    assert result.consistency > 0.9  # synthetic obeys Neupert by construction
