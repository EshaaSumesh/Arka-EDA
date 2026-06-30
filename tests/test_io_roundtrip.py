"""Reader round-trip tests on tiny synthetic FITS files.

We build minimal SoLEXS-shaped and HEL1OS-shaped FITS tables in a tmp dir and
confirm the readers return the right shapes, units and time conversion, without
needing the large real PRADAN files.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from arka.io.hel1os import read_hel1os_lc
from arka.io.solexs import read_solexs_lc
from arka.timeseries import mjd_to_unix


def _write_solexs(tmp: Path) -> tuple[Path, Path]:
    time = np.arange(1707696000.0, 1707696000.0 + 100, 1.0)
    counts = np.linspace(5.0, 50.0, time.size)
    cols = fits.ColDefs([
        fits.Column(name="TIME", format="D", array=time),
        fits.Column(name="COUNTS", format="D", array=counts),
    ])
    rate_hdu = fits.BinTableHDU.from_columns(cols, name="RATE")
    rate_hdu.header["HDUCLAS1"] = "LIGHTCURVE"
    rate_hdu.header["INSTRUME"] = "SoLEXS"
    lc_path = tmp / "solexs.lc"
    fits.HDUList([fits.PrimaryHDU(), rate_hdu]).writeto(lc_path, overwrite=True)

    start = np.array([time[0]])
    stop = np.array([time[0] + 49])  # only first 50 s are "good"
    gti_cols = fits.ColDefs([
        fits.Column(name="START", format="D", array=start),
        fits.Column(name="STOP", format="D", array=stop),
    ])
    gti_hdu = fits.BinTableHDU.from_columns(gti_cols, name="GTI")
    gti_path = tmp / "solexs.gti"
    fits.HDUList([fits.PrimaryHDU(), gti_hdu]).writeto(gti_path, overwrite=True)
    return lc_path, gti_path


def _write_hel1os(window: Path) -> None:
    (window / "cdte").mkdir(parents=True, exist_ok=True)
    mjd = 60352.5 + np.arange(0, 100) / 86400.0
    ctr = np.linspace(1.0, 10.0, mjd.size)
    cols = fits.ColDefs([
        fits.Column(name="MJD", format="D", array=mjd),
        fits.Column(name="ISOT", format="30A", array=["2024-02-12T12:00:00"] * mjd.size),
        fits.Column(name="CTR", format="D", array=ctr),
        fits.Column(name="STAT_ERR", format="D", array=np.sqrt(ctr)),
    ])
    hdu = fits.BinTableHDU.from_columns(cols, name="CDTE1_LC_BAND_5.00KEV_TO_20.00KEV")
    hdu.header["DETNAM"] = "CdTe1"
    hdu.header["INSTRUME"] = "HEL1OS"
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(
        window / "cdte" / "lightcurve_cdte1.fits", overwrite=True
    )


def test_solexs_reader_applies_gti(tmp_path: Path):
    lc_path, gti_path = _write_solexs(tmp_path)
    lc = read_solexs_lc(lc_path, gti_path)
    # Only the first 50 good seconds survive the GTI.
    assert lc.n == 50
    assert lc.instrument == "SoLEXS"
    assert np.all(np.diff(lc.time) > 0)


def test_hel1os_reader_converts_mjd(tmp_path: Path):
    window = tmp_path / "win1"
    _write_hel1os(window)
    lc = read_hel1os_lc([window], "cdte1", gap_seconds=5.0)
    assert lc.n == 100
    assert lc.instrument == "HEL1OS"
    # First sample time should equal the MJD converted to Unix seconds.
    assert lc.time[0] == pytest.approx(mjd_to_unix(60352.5), abs=1e-3)


def test_hel1os_marks_gap_between_windows(tmp_path: Path):
    w1 = tmp_path / "w1"
    w2 = tmp_path / "w2"
    _write_hel1os(w1)
    # second window starts an hour later -> a real duty-cycle gap
    (w2 / "cdte").mkdir(parents=True, exist_ok=True)
    mjd = 60352.5 + 1.0 / 24.0 + np.arange(0, 100) / 86400.0
    ctr = np.linspace(1.0, 10.0, mjd.size)
    cols = fits.ColDefs([
        fits.Column(name="MJD", format="D", array=mjd),
        fits.Column(name="ISOT", format="30A", array=["x"] * mjd.size),
        fits.Column(name="CTR", format="D", array=ctr),
        fits.Column(name="STAT_ERR", format="D", array=np.sqrt(ctr)),
    ])
    hdu = fits.BinTableHDU.from_columns(cols, name="CDTE1_LC_BAND_5.00KEV_TO_20.00KEV")
    hdu.header["DETNAM"] = "CdTe1"
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(
        w2 / "cdte" / "lightcurve_cdte1.fits", overwrite=True
    )
    lc = read_hel1os_lc([w1, w2], "cdte1", gap_seconds=5.0)
    # exactly one NaN gap marker inserted between the two windows
    assert int(np.sum(~np.isfinite(lc.rate))) == 1
