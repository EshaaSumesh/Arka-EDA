"""Forecasting tiers.

Two tiers separated by confidence:

  - deterministic (Neupert-driven): the moment the impulsive hard rise is
    detected, the running causal time-integral of the hard flux estimates the
    soft peak time and magnitude ahead of the actual peak, and from the
    (forward-modelled) soft peak a GOES-equivalent class. Gated on the per-event
    Neupert-consistency value; degrades to low confidence rather than emitting a
    confident wrong answer. A light classifier maps the early impulsive signature
    to a B/C/M/X bucket.

  - probabilistic (short-horizon): the probability of a flare of at least a
    target class within the next N minutes, from a rolling causal window over
    both channels, with calibrated output and skill reported against a
    climatological baseline.

Honesty: any SoLEXS/HEL1OS-derived class is a forward-modelled GOES-equivalent
estimate with uncertainty, never a direct measurement. Neither instrument covers
the GOES 1 to 8 Angstrom band.
"""

from arka.forecast.classmap import (
    goes_class_letter,
    soft_peak_to_goes_equivalent,
    GoesEquivalentClass,
)
from arka.forecast.deterministic import (
    DeterministicForecast,
    forecast_from_hard_rise,
)
from arka.forecast.classifier import EarlyClassifier
from arka.forecast.features import FEATURE_NAMES, build_feature_matrix, feature_at
from arka.forecast.probabilistic import (
    ProbabilisticReport,
    build_labels,
    train_and_evaluate,
)

__all__ = [
    "goes_class_letter",
    "soft_peak_to_goes_equivalent",
    "GoesEquivalentClass",
    "DeterministicForecast",
    "forecast_from_hard_rise",
    "EarlyClassifier",
    "FEATURE_NAMES",
    "build_feature_matrix",
    "feature_at",
    "ProbabilisticReport",
    "build_labels",
    "train_and_evaluate",
]
