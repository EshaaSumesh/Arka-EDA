"""HEL1OS Level-1 hard X-ray reader.

Each detector light curve is a FITS binary table in a band-named extension, for
example CDTE1_LC_BAND_5.00KEV_TO_20.00KEV, with columns MJD (double), ISOT
(string), CTR (count rate, counts/s) and STAT_ERR. Time is converted from MJD to
Unix seconds so it aligns with SoLEXS.

A single day is split into several observation windows on PRADAN. We merge the
windows for one detector into one series and mark the duty-cycle gaps between
them as NaN, rather than interpolating across a real gap.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits

from arka.timeseries import LightCurve, mjd_to_unix

_SUBSYSTEM = {
    "cdte1": ("cdte", "lightcurve_cdte1.fits"),
    "cdte2": ("cdte", "lightcurve_cdte2.fits"),
    "czt1": ("czt", "lightcurve_czt1.fits"),
    "czt2": ("czt", "lightcurve_czt2.fits"),
}


def detector_lc_path(window_dir: str | Path, detector: str) -> Path:
    """Resolve the light-curve FITS path for a detector inside a window dir."""
    key = detector.strip().lower()
    if key not in _SUBSYSTEM:
        raise ValueError(
            f"Unknown HEL1OS detector '{detector}'. Expected one of {sorted(_SUBSYSTEM)}"
        )
    subdir, filename = _SUBSYSTEM[key]
    return Path(window_dir) / subdir / filename


def _read_one_window(path: str | Path) -> tuple[np.ndarray, np.ndarray, dict]:
    path = Path(path)
    with fits.open(path) as hdul:
        lc_hdu = None
        for hdu in hdul:
            if isinstance(hdu, fits.BinTableHDU):
                cols = {c.upper() for c in hdu.columns.names}
                if {"MJD", "CTR"}.issubset(cols):
                    lc_hdu = hdu
                    break
        if lc_hdu is None:
            raise ValueError(f"No MJD/CTR light-curve extension in {path}")
        mjd = np.asarray(lc_hdu.data["MJD"], dtype=float)
        ctr = np.asarray(lc_hdu.data["CTR"], dtype=float)
        meta = {
            "extname": str(lc_hdu.header.get("EXTNAME", "")).strip(),
            "detnam": str(lc_hdu.header.get("DETNAM", "")).strip(),
            "instrument": str(lc_hdu.header.get("INSTRUME", "HEL1OS")).strip(),
        }
    time = np.asarray(mjd_to_unix(mjd), dtype=float)
    finite = np.isfinite(time) & np.isfinite(ctr)
    return time[finite], ctr[finite], meta


def read_hel1os_lc(
    window_dirs: list[str | Path],
    detector: str,
    gap_seconds: float = 5.0,
) -> LightCurve:
    """Read and merge a detector's light curve across observation windows.

    Windows are concatenated in time order. Where consecutive samples are
    separated by more than gap_seconds, a single NaN sample is inserted at the
    midpoint so downstream code and plots show an honest break instead of a line
    drawn across a duty-cycle gap.
    """
    if not window_dirs:
        raise ValueError("No HEL1OS window directories supplied")

    segments: list[tuple[np.ndarray, np.ndarray]] = []
    meta: dict = {}
    for wd in window_dirs:
        path = detector_lc_path(wd, detector)
        if not path.exists():
            continue
        t, c, m = _read_one_window(path)
        if t.size == 0:
            continue
        segments.append((t, c))
        if not meta:
            meta = m

    if not segments:
        raise FileNotFoundError(
            f"No readable HEL1OS '{detector}' light curves under {window_dirs}"
        )

    segments.sort(key=lambda s: s[0][0])
    times = np.concatenate([s[0] for s in segments])
    rates = np.concatenate([s[1] for s in segments])

    order = np.argsort(times)
    times, rates = times[order], rates[order]

    # Insert explicit NaN breaks at duty-cycle gaps so we never interpolate across.
    out_t: list[float] = []
    out_r: list[float] = []
    for i in range(times.size):
        if i > 0:
            dt = times[i] - times[i - 1]
            if dt > gap_seconds:
                out_t.append(times[i - 1] + dt / 2.0)
                out_r.append(np.nan)
        out_t.append(times[i])
        out_r.append(rates[i])

    meta["source_windows"] = [str(Path(w)) for w in window_dirs]
    meta["detector"] = detector
    return LightCurve(
        time=np.asarray(out_t, dtype=float),
        rate=np.asarray(out_r, dtype=float),
        label=f"HEL1OS {detector.upper()}",
        instrument=meta.get("instrument", "HEL1OS"),
        meta=meta,
    )
