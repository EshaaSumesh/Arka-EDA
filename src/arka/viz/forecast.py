"""Figures for the detection and forecasting stack.

  1. detection overlay: the soft and hard light curves over the headline window
     with detected onsets and peaks marked in each band.
  2. forecast trajectory: how the deterministic Neupert forecast (forward-modelled
     class and Neupert consistency) evolves as the hard rise develops, against the
     actual soft peak.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from arka.preprocess.align import to_log_flux  # noqa: E402


def _dates(unix_time):
    return mdates.date2num(
        [datetime.fromtimestamp(t, tz=timezone.utc) for t in unix_time]
    )


def plot_detection_overlay(
    pair, soft_events, hard_events, day_label, out_path
):
    """Soft and hard light curves with detected onsets/peaks marked."""
    out_path = Path(out_path)
    times = _dates(pair.time)
    fig, ax_s = plt.subplots(figsize=(11, 6))
    ax_h = ax_s.twinx()

    ax_s.plot(times, to_log_flux(pair.soft), color="tab:red", lw=1.3,
              label="SoLEXS soft (log counts/s)")
    ax_h.plot(times, to_log_flux(pair.hard), color="tab:blue", lw=0.9, alpha=0.8,
              label="HEL1OS hard (log counts/s)")

    lo, hi = pair.time[0], pair.time[-1]
    for e in soft_events:
        if lo <= e.onset_time <= hi:
            ax_s.axvline(_dates([e.onset_time])[0], color="tab:red", ls=":", lw=0.8, alpha=0.6)
        if lo <= e.peak_time <= hi:
            ax_s.axvline(_dates([e.peak_time])[0], color="tab:red", ls="--", lw=0.8, alpha=0.5)
    for e in hard_events:
        if lo <= e.onset_time <= hi:
            ax_h.axvline(_dates([e.onset_time])[0], color="tab:blue", ls=":", lw=0.8, alpha=0.6)

    ax_s.set_xlabel("Time (UTC)")
    ax_s.set_ylabel("log10 SoLEXS counts/s", color="tab:red")
    ax_h.set_ylabel("log10 HEL1OS counts/s", color="tab:blue")
    ax_s.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax_s.set_title(
        f"Per-band causal detection, {day_label}\n"
        "dotted = onset, dashed = soft peak; hard onsets lead soft peaks"
    )
    ax_s.tick_params(axis="y", labelcolor="tab:red")
    ax_h.tick_params(axis="y", labelcolor="tab:blue")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_forecast_trajectory(
    decision_times, forecast_classes_wm2, consistencies,
    actual_soft_peak_time, actual_class_wm2, day_label, out_path
):
    """Forward-modelled class estimate and Neupert consistency vs decision time."""
    out_path = Path(out_path)
    d = _dates(decision_times)
    fig, ax = plt.subplots(figsize=(11, 6))

    log_f = np.log10(np.clip(forecast_classes_wm2, 1e-9, None))
    ax.plot(d, log_f, color="tab:purple", marker="o", ms=3, lw=1.3,
            label="forward-modelled GOES-equivalent class (estimate)")
    ax.axhline(np.log10(actual_class_wm2), color="k", ls="--", lw=1.0,
               label=f"actual soft peak (GOES M6.6 context)")
    ax.axvline(_dates([actual_soft_peak_time])[0], color="tab:red", ls=":", lw=1.0,
               label="actual soft peak time")

    # class band gridlines
    for letter, floor in [("X", -4), ("M", -5), ("C", -6), ("B", -7)]:
        ax.axhline(floor, color="grey", ls=":", lw=0.5, alpha=0.5)
        ax.text(d[0], floor + 0.03, letter, color="grey", fontsize=8)

    ax2 = ax.twinx()
    ax2.plot(d, consistencies, color="tab:green", lw=1.0, alpha=0.7,
             label="Neupert consistency so far")
    ax2.set_ylabel("Neupert consistency", color="tab:green")
    ax2.set_ylim(-1, 1)
    ax2.tick_params(axis="y", labelcolor="tab:green")

    ax.set_xlabel("Forecast decision time (UTC)")
    ax.set_ylabel("log10 GOES-equivalent flux (W/m2), ESTIMATE")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.set_title(
        f"Deterministic Neupert early-warning forecast, {day_label}\n"
        "class estimate sharpens and gains confidence as the hard rise develops"
    )
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="lower right", fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
