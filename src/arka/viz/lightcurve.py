"""Figures for the EDA.

Two figures:
  1. Combined soft and hard light curves in log flux, with the hard and soft
     peaks marked and the lead time annotated. This is the figure that shows the
     impulsive hard rise leading the soft peak on real Aditya-L1 data.
  2. The Neupert overlay: the cumulative hard integral on the soft curve, to show
     whether the integrated hard flux tracks the soft rise.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless, file output only
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from arka.neupert import NeupertResult  # noqa: E402
from arka.preprocess.align import AlignedPair, to_log_flux  # noqa: E402


def _to_mpl_dates(unix_time: np.ndarray) -> np.ndarray:
    return mdates.date2num(
        [datetime.fromtimestamp(t, tz=timezone.utc) for t in unix_time]
    )


def plot_combined_lightcurve(
    pair: AlignedPair,
    result: NeupertResult,
    day_label: str,
    out_path: str | Path,
) -> Path:
    """Soft and hard channels on twin log axes with peaks and lead time marked."""
    out_path = Path(out_path)
    times = _to_mpl_dates(pair.time)

    soft_log = to_log_flux(pair.soft)
    hard_log = to_log_flux(pair.hard)

    fig, ax_soft = plt.subplots(figsize=(11, 6))
    ax_hard = ax_soft.twinx()

    l_soft, = ax_soft.plot(
        times, soft_log, color="tab:red", lw=1.4, label="SoLEXS soft (2-22 keV)"
    )
    l_hard, = ax_hard.plot(
        times, hard_log, color="tab:blue", lw=1.0, alpha=0.8,
        label="HEL1OS hard (5-20 keV)",
    )

    hard_peak = _to_mpl_dates(np.array([result.hard_peak_time]))[0]
    soft_peak = _to_mpl_dates(np.array([result.soft_peak_time]))[0]
    ax_hard.axvline(hard_peak, color="tab:blue", ls="--", lw=1.0, alpha=0.7)
    ax_soft.axvline(soft_peak, color="tab:red", ls="--", lw=1.0, alpha=0.7)

    ax_soft.annotate(
        f"hard peak\n(impulsive)",
        xy=(hard_peak, ax_soft.get_ylim()[1]),
        xytext=(-5, -14), textcoords="offset points",
        ha="right", va="top", color="tab:blue", fontsize=9,
    )
    ax_soft.annotate(
        f"soft peak",
        xy=(soft_peak, ax_soft.get_ylim()[1]),
        xytext=(5, -14), textcoords="offset points",
        ha="left", va="top", color="tab:red", fontsize=9,
    )

    lead_min = result.lead_time_minutes
    mid = (hard_peak + soft_peak) / 2.0
    ax_soft.annotate(
        f"lead time {lead_min:.1f} min",
        xy=(mid, ax_soft.get_ylim()[0]),
        xytext=(0, 12), textcoords="offset points",
        ha="center", va="bottom", fontsize=10, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="grey", alpha=0.8),
    )

    ax_soft.set_xlabel("Time (UTC)")
    ax_soft.set_ylabel("log10 SoLEXS counts/s", color="tab:red")
    ax_hard.set_ylabel("log10 HEL1OS counts/s", color="tab:blue")
    ax_soft.tick_params(axis="y", labelcolor="tab:red")
    ax_hard.tick_params(axis="y", labelcolor="tab:blue")
    ax_soft.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax_soft.set_title(
        f"Aditya-L1 combined soft and hard X-ray light curves, {day_label}\n"
        f"Hard impulsive rise leads the soft peak (Neupert consistency "
        f"{result.consistency:.2f})"
    )
    ax_soft.legend(handles=[l_soft, l_hard], loc="upper left")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_neupert_overlay(
    pair: AlignedPair,
    result: NeupertResult,
    day_label: str,
    out_path: str | Path,
) -> Path:
    """Overlay the cumulative hard integral (scaled) on the soft light curve."""
    out_path = Path(out_path)
    times = _to_mpl_dates(pair.time)

    soft = pair.soft
    integ = result.integrated_hard

    # Scale the integral to the soft range over the rise for visual comparison.
    rise = pair.time <= result.soft_peak_time
    s_fin = soft[rise & np.isfinite(soft)]
    i_fin = integ[rise & np.isfinite(integ)]
    if s_fin.size and i_fin.size and np.ptp(i_fin) > 0:
        scale = np.ptp(s_fin) / np.ptp(i_fin)
        offset = np.nanmin(s_fin) - np.nanmin(i_fin) * scale
        integ_scaled = integ * scale + offset
    else:
        integ_scaled = integ

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(times, soft, color="tab:red", lw=1.4, label="SoLEXS soft flux (observed)")
    ax.plot(
        times, integ_scaled, color="tab:blue", lw=1.6, ls="-",
        label="Integral of HEL1OS hard flux (Neupert proxy, scaled)",
    )

    soft_peak = _to_mpl_dates(np.array([result.soft_peak_time]))[0]
    ax.axvline(soft_peak, color="tab:red", ls="--", lw=1.0, alpha=0.6)

    ax.set_xlabel("Time (UTC)")
    ax.set_ylabel("SoLEXS counts/s (linear)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.set_title(
        f"Neupert check, {day_label}: integrated hard flux vs observed soft rise\n"
        f"Consistency (correlation on rise) = {result.consistency:.2f}, "
        f"lead time {result.lead_time_minutes:.1f} min"
    )
    ax.legend(loc="upper left")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
