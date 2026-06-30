"""GOES-equivalent class mapping, forward-modelled and honest.

SoLEXS and HEL1OS do not cover the GOES 1 to 8 Angstrom band, so neither reads a
flare class off the data. We forward-model a GOES-equivalent flux from the soft
peak counts/s through a calibrated log-linear relation, carry an explicit
uncertainty in dex, and convert to a class letter. Every value produced here is
an ESTIMATE with uncertainty, never a measurement.

The calibration is a single log-linear map, slope and intercept in
log10 space, anchored on the known 12 Feb 2024 M6.6 event:

    log10(F_goes_wm2) = slope * log10(soft_peak_cps) + intercept

With one anchor we fix the intercept at unit slope; more events would fit both
and tighten the uncertainty. This is stated plainly rather than hidden.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


_CLASS_FLOORS = [
    ("X", 1e-4),
    ("M", 1e-5),
    ("C", 1e-6),
    ("B", 1e-7),
    ("A", 1e-8),
]


def goes_class_letter(flux_wm2: float) -> str:
    """Map a GOES long-channel flux (W/m2) to a class letter and sub-class."""
    if not math.isfinite(flux_wm2) or flux_wm2 <= 0:
        return "sub-A"
    for letter, floor in _CLASS_FLOORS:
        if flux_wm2 >= floor:
            return f"{letter}{flux_wm2 / floor:.1f}"
    return f"A{flux_wm2 / 1e-8:.1f}"


def class_bucket(flux_wm2: float) -> str:
    """Coarse B/C/M/X bucket (sub-B collapses to B for the classifier labels)."""
    if not math.isfinite(flux_wm2) or flux_wm2 <= 0:
        return "B"
    if flux_wm2 >= 1e-4:
        return "X"
    if flux_wm2 >= 1e-5:
        return "M"
    if flux_wm2 >= 1e-6:
        return "C"
    return "B"


@dataclass
class GoesEquivalentClass:
    """A forward-modelled GOES-equivalent class with uncertainty."""

    flux_wm2: float
    flux_lo_wm2: float
    flux_hi_wm2: float
    class_letter: str
    class_lo: str
    class_hi: str
    bucket: str
    sigma_dex: float

    @property
    def is_estimate(self) -> bool:
        return True

    def summary(self) -> str:
        return (
            f"GOES-equivalent {self.class_letter} "
            f"(forward-modelled estimate, {self.sigma_dex:.1f} dex 1-sigma, "
            f"range {self.class_lo}-{self.class_hi}); not a direct measurement"
        )


def soft_peak_to_goes_equivalent(
    soft_peak_cps: float,
    slope: float,
    intercept: float,
    sigma_dex: float = 0.5,
) -> GoesEquivalentClass:
    """Forward-model a GOES-equivalent class from the soft peak counts/s.

    Returns the central estimate plus a +/- sigma_dex band in log10 flux,
    surfaced as a class range so the uncertainty is never hidden.
    """
    if soft_peak_cps <= 0 or not math.isfinite(soft_peak_cps):
        nan = float("nan")
        return GoesEquivalentClass(nan, nan, nan, "unknown", "unknown", "unknown", "B", sigma_dex)
    log_f = slope * math.log10(soft_peak_cps) + intercept
    f = 10.0 ** log_f
    f_lo = 10.0 ** (log_f - sigma_dex)
    f_hi = 10.0 ** (log_f + sigma_dex)
    return GoesEquivalentClass(
        flux_wm2=f,
        flux_lo_wm2=f_lo,
        flux_hi_wm2=f_hi,
        class_letter=goes_class_letter(f),
        class_lo=goes_class_letter(f_lo),
        class_hi=goes_class_letter(f_hi),
        bucket=class_bucket(f),
        sigma_dex=sigma_dex,
    )
