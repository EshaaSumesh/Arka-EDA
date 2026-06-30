"""Separate-plus-associated flare catalogues.

Three products, all queryable:
  - an independent soft X-ray catalogue (SoLEXS),
  - an independent hard X-ray catalogue (HEL1OS),
  - an association layer linking matched soft/hard events in time into a combined
    record carrying the hard onset, the soft onset and peak, the
    impulsive-to-gradual delay, the early hard-band activity, and a per-event
    Neupert-consistency value.

The soft and hard catalogues are never collapsed away; the combined product sits
on top of them. Everything serialises to CSV and JSON under outputs/.
"""

from arka.catalogue.records import SoftRecord, HardRecord, CombinedRecord
from arka.catalogue.build import (
    build_soft_catalogue,
    build_hard_catalogue,
    associate,
)
from arka.catalogue.io import (
    write_soft_catalogue,
    write_hard_catalogue,
    write_combined_catalogue,
)

__all__ = [
    "SoftRecord",
    "HardRecord",
    "CombinedRecord",
    "build_soft_catalogue",
    "build_hard_catalogue",
    "associate",
    "write_soft_catalogue",
    "write_hard_catalogue",
    "write_combined_catalogue",
]
