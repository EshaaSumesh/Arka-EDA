"""Forecast tests: deterministic lead/class on a synthetic Neupert case, the
class map, the early classifier, and probabilistic feature shape and causality.
"""

from __future__ import annotations

import numpy as np

from arka.forecast.classmap import goes_class_letter, soft_peak_to_goes_equivalent
from arka.forecast.classifier import EarlyClassifier
from arka.forecast.deterministic import forecast_from_hard_rise
from arka.forecast.features import FEATURE_NAMES, build_feature_matrix, feature_at
from arka.forecast.probabilistic import build_labels
from arka.neupert import cumulative_integral


def _synthetic_neupert(cad=1.0):
    """Hard burst peaks at 300 s; soft is its running integral, peaks later."""
    t = np.arange(0, 1200, cad)
    hard = 50.0 * np.exp(-0.5 * ((t - 300.0) / 40.0) ** 2)
    soft = 30.0 + np.cumsum(hard) * cad * 0.05
    # soft saturates and slowly decays after the integral plateaus
    return t, soft, hard


def test_class_letter_boundaries():
    assert goes_class_letter(1e-4).startswith("X")
    assert goes_class_letter(6.6e-5).startswith("M")
    assert goes_class_letter(3e-6).startswith("C")
    assert goes_class_letter(5e-7).startswith("B")


def test_soft_peak_to_goes_equivalent_carries_uncertainty():
    g = soft_peak_to_goes_equivalent(526.0, slope=1.0, intercept=-6.9, sigma_dex=0.5)
    assert g.is_estimate
    # 526 cps with this calibration is around M-class.
    assert g.class_letter.startswith("M")
    # the band must bracket the central estimate.
    assert g.flux_lo_wm2 < g.flux_wm2 < g.flux_hi_wm2


def test_deterministic_forecast_recovers_lead_and_class():
    cad = 1.0
    t, soft, hard = _synthetic_neupert(cad)
    onset_i = 200  # before the hard rise
    decision_i = 320  # shortly after the hard peak
    f = forecast_from_hard_rise(
        t, soft, hard, decision_i, cad, class_calib_log=(1.0, -6.9),
        consistency_floor=0.6, class_sigma_dex=0.5, onset_index=onset_i,
    )
    # the synthetic obeys Neupert by construction, so consistency is high.
    assert f.consistency_so_far > 0.9
    assert f.confidence == "high"
    # the forecast peak time is in the future relative to the decision.
    assert f.forecast_soft_peak_time >= f.decision_time
    # the projected peak is at least the soft level already seen.
    assert f.forecast_soft_peak_rate >= soft[decision_i] - 1e-6


def test_deterministic_degrades_when_neupert_fails():
    cad = 1.0
    t = np.arange(0, 1200, cad)
    hard = 50.0 * np.exp(-0.5 * ((t - 300.0) / 40.0) ** 2)
    # soft that does NOT track the hard integral (anti-correlated noise)
    rng = np.random.default_rng(0)
    soft = 100.0 - np.cumsum(hard) * cad * 0.05 + rng.normal(0, 1, t.size)
    f = forecast_from_hard_rise(
        t, soft, hard, 320, cad, class_calib_log=(1.0, -6.9),
        consistency_floor=0.6, class_sigma_dex=0.5, onset_index=200,
    )
    assert f.confidence == "low"
    # low confidence widens the class uncertainty band.
    assert f.goes_equivalent.sigma_dex >= 1.0


def test_deterministic_is_causal():
    """Forecast at decision_i must not change if future samples change."""
    cad = 1.0
    t, soft, hard = _synthetic_neupert(cad)
    di = 320
    f_full = forecast_from_hard_rise(
        t, soft, hard, di, cad, (1.0, -6.9), onset_index=200
    )
    soft2 = soft.copy()
    hard2 = hard.copy()
    soft2[di + 1 :] += 1000.0  # perturb the future only
    hard2[di + 1 :] += 1000.0
    f_cut = forecast_from_hard_rise(
        t, soft2, hard2, di, cad, (1.0, -6.9), onset_index=200
    )
    assert f_full.forecast_soft_peak_rate == f_cut.forecast_soft_peak_rate
    assert f_full.consistency_so_far == f_cut.consistency_so_far


def test_early_classifier_fallback_and_fit():
    clf = EarlyClassifier()
    # single class -> fallback rule
    X1 = np.array([[1.0, 1.0, 1.0]] * 5)
    clf.fit(X1, ["M"] * 5)
    assert clf.backend == "rule"
    assert clf.predict_bucket(np.array([10.0, 1.0, 1.0])) in {"B", "C", "M", "X"}

    # multi-class with enough rows -> model
    rng = np.random.default_rng(0)
    X = np.vstack([
        rng.normal(1, 0.1, (10, 3)),
        rng.normal(5, 0.1, (10, 3)),
    ])
    y = ["C"] * 10 + ["M"] * 10
    clf2 = EarlyClassifier().fit(X, y)
    assert clf2.backend in {"gradient_boost", "logistic"}


def test_feature_matrix_shape_and_causality():
    cad = 1.0
    t, soft, hard = _synthetic_neupert(cad)
    X, ts = build_feature_matrix(t, soft, hard, window_s=120, step_s=30, cadence=cad)
    assert X.shape[1] == len(FEATURE_NAMES)
    assert X.shape[0] == ts.size

    # a single feature at index i must not change if the future changes.
    integ = cumulative_integral(t, hard)
    i = 400
    f1 = feature_at(t, soft, hard, integ, i, window_s=120)
    soft2 = soft.copy()
    soft2[i + 1 :] += 500.0
    hard2 = hard.copy()
    hard2[i + 1 :] += 500.0
    integ2 = cumulative_integral(t, hard2)
    f2 = feature_at(t, soft2, hard2, integ2, i, window_s=120)
    assert np.allclose(f1, f2)


def test_labels_use_only_future_for_target():
    # one qualifying flare onset at t=500; samples within horizon before it are 1.
    feat_t = np.arange(0, 1000, 50.0)
    onset_t = np.array([500.0])
    peak_rates = np.array([1000.0])
    y = build_labels(feat_t, onset_t, peak_rates, horizon_s=120, target_peak_rate=100.0)
    # t in (380, 500] should be positive (onset within next 120 s)
    assert y[np.argmin(np.abs(feat_t - 400))] == 1
    assert y[np.argmin(np.abs(feat_t - 450))] == 1
    # t well before is negative
    assert y[np.argmin(np.abs(feat_t - 100))] == 0
    # t after the onset is negative (the onset is in the past, not the future)
    assert y[np.argmin(np.abs(feat_t - 600))] == 0
