"""Catalogue and association tests on known overlapping events."""

from __future__ import annotations

import numpy as np

from arka.catalogue.build import associate, build_hard_catalogue, build_soft_catalogue
from arka.detect.events import DetectedEvent


def _soft_event(onset, peak, end, rate):
    return DetectedEvent(
        band="soft", onset_time=onset, peak_time=peak, end_time=end,
        peak_rate=rate, onset_rate=30.0, baseline_rate=30.0, trigger="threshold",
    )


def _hard_event(onset, peak, end, rate):
    return DetectedEvent(
        band="hard", onset_time=onset, peak_time=peak, end_time=end,
        peak_rate=rate, onset_rate=1.0, baseline_rate=1.0, trigger="cusum",
    )


def test_build_catalogues_assign_ids_in_time_order():
    soft = build_soft_catalogue([
        _soft_event(200, 260, 400, 100),
        _soft_event(0, 60, 150, 80),
    ])
    assert [s.event_id for s in soft] == ["S000", "S001"]
    assert soft[0].onset_time == 0  # sorted by onset


def test_association_links_overlapping_soft_hard():
    # hard onset leads the soft onset by 120 s -> should associate.
    soft_evts = [_soft_event(1000, 1300, 1800, 400)]
    hard_evts = [_hard_event(880, 980, 1100, 50)]
    soft_cat = build_soft_catalogue(soft_evts)
    hard_cat = build_hard_catalogue(hard_evts)

    # synthetic aligned grid where soft tracks the integral of hard.
    t = np.arange(800, 1900, 1.0)
    hard = 50 * np.exp(-0.5 * ((t - 980) / 60.0) ** 2)
    soft = 30 + np.cumsum(hard) * 0.02
    combined = associate(
        soft_cat, hard_cat, t, soft, hard,
        hard_before_soft_s=600, soft_before_hard_s=180, early_hard_window_s=120,
    )
    matched = [c for c in combined if c.association == "matched"]
    assert len(matched) == 1
    m = matched[0]
    assert m.soft_id == "S000" and m.hard_id == "H000"
    # impulsive-to-gradual delay = soft peak (1300) - hard onset (880) = 420 s
    assert abs(m.impulsive_to_gradual_delay_s - 420.0) < 1.0
    assert m.neupert_consistency is not None and m.neupert_consistency > 0.9
    assert m.early_hard_mean_cps is not None


def test_association_emits_unmatched_both_sides():
    # a soft with no nearby hard, and a hard with no nearby soft.
    soft_cat = build_soft_catalogue([_soft_event(0, 60, 200, 100)])
    hard_cat = build_hard_catalogue([_hard_event(5000, 5050, 5200, 40)])
    t = np.arange(0, 6000, 1.0)
    hard = np.zeros_like(t)
    soft = np.full_like(t, 30.0)
    combined = associate(soft_cat, hard_cat, t, soft, hard)
    kinds = sorted(c.association for c in combined)
    assert kinds == ["hard-only", "soft-only"]
