"""SoLEXS Level-1 SDD2 reader.

The Level-1 light curve is an OGIP-compliant, gzipped FITS file. The RATE
extension is a binary table with columns TIME (Unix seconds, double) and COUNTS
(per second, double). A separate GTI file lists good time intervals as
START/STOP pairs; we keep only samples inside a good interval.

Data is FITS, read with astropy. It is not CDF. SDD2 only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits

from arka.timeseries import LightCurve


def _find_rate_hdu(hdul: fits.HDUList) -> fits.BinTableHDU:
    for hdu in hdul:
        if isinstance(hdu, fits.BinTableHDU):
            extname = str(hdu.header.get("EXTNAME", "")).strip().upper()
            cls1 = str(hdu.header.get("HDUCLAS1", "")).strip().upper()
            if extname == "RATE" or cls1 == "LIGHTCURVE":
                return hdu
    raise ValueError("No RATE / LIGHTCURVE extension found in SoLEXS light curve")


def read_gti(path: str | Path) -> np.ndarray:
    """Read the SoLEXS GTI file, returning an (n, 2) array of START/STOP in Unix s.

    Rows with non-finite or non-positive-duration intervals are dropped, which
    guards against padding rows in the binary table.
    """
    path = Path(path)
    with fits.open(path) as hdul:
        gti_hdu = None
        for hdu in hdul:
            if isinstance(hdu, fits.BinTableHDU):
                if str(hdu.header.get("EXTNAME", "")).strip().upper() == "GTI":
                    gti_hdu = hdu
                    break
        if gti_hdu is None:
            raise ValueError("No GTI extension found in SoLEXS GTI file")
        start = np.asarray(gti_hdu.data["START"], dtype=float)
        stop = np.asarray(gti_hdu.data["STOP"], dtype=float)

    intervals = np.column_stack([start, stop])
    good = (
        np.isfinite(intervals).all(axis=1)
        & (intervals[:, 1] > intervals[:, 0])
        & (intervals[:, 0] > 0)
    )
    return intervals[good]


def apply_gti(time: np.ndarray, rate: np.ndarray, gti: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Keep only samples whose time falls inside any good interval."""
    if gti.size == 0:
        return time, rate
    keep = np.zeros(time.shape, dtype=bool)
    for start, stop in gti:
        keep |= (time >= start) & (time <= stop)
    return time[keep], rate[keep]


def read_solexs_lc(
    lc_path: str | Path,
    gti_path: str | Path | None = None,
) -> LightCurve:
    """Read a SoLEXS SDD2 Level-1 light curve and apply the GTI if supplied.

    Returns a LightCurve in Unix seconds with rate in counts/s.
    """
    lc_path = Path(lc_path)
    with fits.open(lc_path) as hdul:
        rate_hdu = _find_rate_hdu(hdul)
        header = rate_hdu.header
        time = np.asarray(rate_hdu.data["TIME"], dtype=float)
        counts = np.asarray(rate_hdu.data["COUNTS"], dtype=float)
        instrument = str(header.get("INSTRUME", "SoLEXS")).strip()
        detnam = str(header.get("DETNAM", header.get("DATAMODE", "SDD2"))).strip()

    finite = np.isfinite(time) & np.isfinite(counts)
    time, counts = time[finite], counts[finite]

    if gti_path is not None:
        gti = read_gti(gti_path)
        time, counts = apply_gti(time, counts, gti)

    return LightCurve(
        time=time,
        rate=counts,
        label=f"SoLEXS {detnam}",
        instrument=instrument,
        meta={"source": str(lc_path), "detector": detnam},
    )
