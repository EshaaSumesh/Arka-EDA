"""Optional GOES XRS cross-reference.

GOES is supplementary context only, used to note the catalogue class for the
event. The Aditya-L1 soft and hard channels are the primary data, so this module
degrades gracefully: if sunpy is not installed or there is no network, it returns
None and the pipeline continues. We never derive a SoLEXS class here; GOES is
shown for context only.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from arka.timeseries import LightCurve


@dataclass
class GoesResult:
    lightcurve: LightCurve | None
    note: str


def _from_local_file(path: str | Path) -> GoesResult:
    try:
        from astropy.io import fits

        with fits.open(Path(path)) as hdul:
            for hdu in hdul:
                if hasattr(hdu, "columns"):
                    cols = {c.upper() for c in hdu.columns.names}
                    time_col = next((c for c in ("TIME", "TIME_TAG") if c in cols), None)
                    flux_col = next(
                        (c for c in ("XRSB", "B_FLUX", "FLUX", "FLUX_LONG") if c in cols),
                        None,
                    )
                    if time_col and flux_col:
                        t = np.asarray(hdu.data[time_col], dtype=float)
                        f = np.asarray(hdu.data[flux_col], dtype=float)
                        lc = LightCurve(time=t, rate=f, label="GOES XRS-B", instrument="GOES")
                        return GoesResult(lc, f"GOES read from local file {path}")
        return GoesResult(None, f"Local GOES file {path} had no recognised columns")
    except Exception as exc:  # noqa: BLE001 - context only, must not break pipeline
        return GoesResult(None, f"Failed to read local GOES file: {exc}")


def fetch_goes_xrs(
    day: str,
    window_utc: tuple[str, str] | None = None,
    local_file: str | Path | None = None,
) -> GoesResult:
    """Return a GOES XRS-B light curve for context, or None with a reason.

    If local_file is given it is read directly. Otherwise a sunpy Fido fetch is
    attempted, which needs network. Any failure returns None with an explanation
    so the caller can record it in findings without crashing.
    """
    if local_file:
        return _from_local_file(local_file)

    try:
        from sunpy.net import Fido
        from sunpy.net import attrs as a
        from sunpy.timeseries import TimeSeries
    except Exception as exc:  # noqa: BLE001
        return GoesResult(None, f"sunpy not available, GOES skipped: {exc}")

    try:
        if window_utc is not None:
            tstart, tstop = window_utc
        else:
            tstart, tstop = f"{day} 00:00", f"{day} 23:59"
        result = Fido.search(
            a.Time(tstart, tstop),
            a.Instrument("XRS"),
            a.goes.SatelliteNumber(16),
        )
        files = Fido.fetch(result)
        if not files:
            return GoesResult(None, "GOES search returned no files")
        ts = TimeSeries(files, concatenate=True)
        df = ts.to_dataframe()
        col = "xrsb" if "xrsb" in df.columns else df.columns[-1]
        t_unix = df.index.view("int64") / 1e9
        lc = LightCurve(
            time=np.asarray(t_unix, dtype=float),
            rate=np.asarray(df[col].to_numpy(), dtype=float),
            label="GOES XRS-B",
            instrument="GOES",
        )
        return GoesResult(lc, "GOES XRS-B fetched via sunpy Fido")
    except Exception as exc:  # noqa: BLE001
        return GoesResult(None, f"GOES fetch failed, continuing without it: {exc}")
