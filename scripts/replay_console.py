"""Causal-replay alerting console.

There is no live feed, so this streams the archival day causally: at each step it
exposes only past and present samples, never future ones, and runs the online
detectors, the deterministic Neupert early-warning and (optionally) the
probabilistic tier online. It prints and logs alerts:

  - AMBER early warning when the impulsive hard rise is detected, with the
    forward-modelled forecast peak time, the GOES-equivalent class estimate, and
    a lead-time countdown that updates each step.
  - LOCKED when the soft peak confirms, freezing the entry.

A terminal/text console is sufficient. Everything reuses the library code in
src/arka, so the console adds no new physics, only the streaming loop and the
presentation.

Usage:
    python scripts/replay_console.py --config configs/day.yaml
"""

from __future__ import annotations

import argparse
import sys
import time as wallclock
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from arka.config import load_config  # noqa: E402
from arka.detect import BandDetectorConfig, OnlineBandDetector  # noqa: E402
from arka.detect.band import BandDetectorConfig as _BDC  # noqa: E402
from arka.forecast.deterministic import forecast_from_hard_rise  # noqa: E402
from arka.io.hel1os import read_hel1os_lc  # noqa: E402
from arka.io.solexs import read_solexs_lc  # noqa: E402
from arka.preprocess.align import align_channels  # noqa: E402


def _utc_to_unix(s: str) -> float:
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _fmt(t: float | None) -> str:
    if t is None:
        return "--:--:--"
    return datetime.fromtimestamp(t, tz=timezone.utc).strftime("%H:%M:%S")


def main() -> int:
    parser = argparse.ArgumentParser(description="Project Arka causal-replay console")
    parser.add_argument(
        "--config",
        default=str(Path(__file__).resolve().parents[1] / "configs" / "day.yaml"),
    )
    parser.add_argument("--speed", type=float, default=None, help="wall seconds per sim second")
    args = parser.parse_args()

    cfg = load_config(args.config)
    cad = cfg.cadence_seconds()
    out_dir = cfg.outputs_dir()

    rcfg = cfg.replay_cfg()
    stride_s = float(rcfg.get("stride_seconds", 10))
    speed = args.speed if args.speed is not None else float(rcfg.get("speed", 0.0))
    win = rcfg.get("window_utc") or cfg.analysis_window_utc()
    win_unix = (_utc_to_unix(win[0]), _utc_to_unix(win[1])) if win else None
    log_path = out_dir / str(rcfg.get("log_file", "replay_alerts.log"))

    soft_lc = read_solexs_lc(cfg.solexs_lc_path(), cfg.solexs_gti_path())
    hard_lc = read_hel1os_lc(
        cfg.hel1os_window_dirs(), cfg.hel1os_detector(), cfg.hel1os_gap_seconds()
    )
    # warm-up pre-roll: stream from an hour before the display window so the
    # online detectors' trailing baselines are warm when alerting begins. The
    # pre-roll is still causal; it is just earlier archival data.
    preroll_s = 3600.0
    align_lo = (win_unix[0] - preroll_s) if win_unix else None
    align_win = (align_lo, win_unix[1]) if win_unix else None
    pair = align_channels(soft_lc, hard_lc, cad, align_win)
    display_start = win_unix[0] if win_unix else float(pair.time[0])

    soft_cfg = _BDC.from_dict(cfg.detect_cfg("soft"))
    hard_cfg = _BDC.from_dict(cfg.detect_cfg("hard"))
    hard_det = OnlineBandDetector(cfg=hard_cfg, cadence=cad, history_seconds=3600.0)
    soft_det = OnlineBandDetector(cfg=soft_cfg, cadence=cad, history_seconds=7200.0)

    fc = cfg.forecast_cfg().get("deterministic", {})
    calib = tuple(fc.get("class_calib_log", [1.0, -6.9]))
    floor = float(fc.get("consistency_floor", 0.6))
    sigma_dex = float(fc.get("class_sigma_dex", 0.5))

    stride = max(1, int(round(stride_s / cad)))

    log_lines: list[str] = []

    def emit(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    emit("=" * 72)
    emit(f"Project Arka causal-replay console, day {cfg.day}")
    emit("Streaming archival data causally: only past and present samples exposed.")
    emit("Any class is a forward-modelled GOES-equivalent estimate, not a measurement.")
    emit("=" * 72)

    hard_onset_index: int | None = None
    amber_active = False
    locked = False
    last_forecast = None
    last_report_t = -np.inf
    last_summary = ""
    report_every_s = 60.0
    # independent soft-peak tracker for the lock: once amber is up, watch the
    # soft smoothed level, record its running max, and confirm the peak when it
    # falls a clear fraction below that max (only knowable at/after the peak).
    soft_run_max = -np.inf
    soft_run_max_t = None
    soft_peak_confirmed = False
    committed_forecast = None  # frozen once the estimate stabilises (high conf)

    n = pair.n
    sres: dict = {}
    for i in range(0, n, stride):
        t = float(pair.time[i])
        in_display = t >= display_start

        # feed all samples between the previous stride point and now so the
        # online detectors see every sample, but only up to the current index.
        lo = max(0, i - stride + 1)
        for k in range(lo, i + 1):
            sres = soft_det.update(float(pair.time[k]),
                                   float(pair.soft[k]) if np.isfinite(pair.soft[k]) else np.nan)
            hres = hard_det.update(float(pair.time[k]),
                                   float(pair.hard[k]) if np.isfinite(pair.hard[k]) else np.nan)
            if pair.time[k] < display_start:
                continue  # warm-up pre-roll: keep state, do not alert yet
            # latch the amber on the first hard onset and hold it until the soft
            # peak locks the entry; the spiky hard channel may toggle, but the
            # impulsive phase is one event so we do not re-arm on every spike.
            if hres.get("onset") and not amber_active and not locked:
                hard_onset_index = k
                amber_active = True
                last_report_t = -np.inf
                emit("")
                emit(f"[{_fmt(pair.time[k])}] AMBER: impulsive hard rise detected "
                     f"(HEL1OS {cfg.hel1os_detector()}).")

        if not in_display:
            continue

        # while amber is active and not yet locked, update the deterministic
        # forecast causally from the hard rise seen so far, throttled.
        if amber_active and not locked and hard_onset_index is not None and i > hard_onset_index:
            fcst = forecast_from_hard_rise(
                pair.time[: i + 1], pair.soft[: i + 1], pair.hard[: i + 1],
                i, cad, calib, consistency_floor=floor, class_sigma_dex=sigma_dex,
                onset_index=hard_onset_index,
            )
            last_forecast = fcst
            # freeze the committed forecast once the Neupert consistency is
            # strong (>= commit_consistency); this is the operational
            # early-warning we stand behind, before the long decay drifts the
            # running estimate. A higher bar than the bare confidence floor trades
            # a little lead time for a reliable committed class.
            commit_consistency = 0.85
            if (
                committed_forecast is None
                and fcst.confidence == "high"
                and np.isfinite(fcst.consistency_so_far)
                and fcst.consistency_so_far >= commit_consistency
            ):
                committed_forecast = fcst
                emit(f"[{_fmt(t)}] COMMITTED early warning: soft peak "
                     f"~{_fmt(fcst.forecast_soft_peak_time)} UTC, class "
                     f"{fcst.goes_equivalent.class_letter}, lead "
                     f"{(fcst.forecast_soft_peak_time - t)/60:.1f} min "
                     f"(consistency {fcst.consistency_so_far:.2f}).")
            countdown = fcst.forecast_soft_peak_time - t
            summary = f"{fcst.goes_equivalent.class_letter}/{fcst.confidence}"
            if (t - last_report_t) >= report_every_s or summary != last_summary:
                emit(f"[{_fmt(t)}] AMBER forecast: soft peak ~{_fmt(fcst.forecast_soft_peak_time)} "
                     f"UTC, class {fcst.goes_equivalent.class_letter} "
                     f"({fcst.confidence}), consistency {fcst.consistency_so_far:.2f}, "
                     f"lead {countdown/60:.1f} min.")
                last_report_t = t
                last_summary = summary

            # track the soft running max for the lock
            sm_soft = sres.get("smoothed", np.nan)
            if np.isfinite(sm_soft) and sm_soft > soft_run_max:
                soft_run_max = sm_soft
                soft_run_max_t = t
            # confirm the soft peak once it has clearly turned over
            if (
                not soft_peak_confirmed
                and soft_run_max_t is not None
                and soft_run_max > 0
                and np.isfinite(sm_soft)
                and sm_soft < 0.85 * soft_run_max
                and (t - soft_run_max_t) > 30.0
            ):
                soft_peak_confirmed = True
                locked = True
                amber_active = False
                emit("")
                emit(f"[{_fmt(t)}] LOCKED: soft peak confirmed at "
                     f"{_fmt(soft_run_max_t)} UTC, peak {soft_run_max:.0f} counts/s.")
                ref = committed_forecast or last_forecast
                if ref is not None:
                    err = (soft_run_max_t - ref.forecast_soft_peak_time) / 60.0
                    emit(f"          committed early warning forecast soft peak "
                         f"{_fmt(ref.forecast_soft_peak_time)} UTC ({err:+.1f} min vs actual), "
                         f"forward-modelled class {ref.goes_equivalent.class_letter}.")

        if speed > 0:
            wallclock.sleep(speed * stride_s)

    if not amber_active and not locked:
        emit("")
        emit("Replay complete: no impulsive hard onset fired in the window.")
    elif amber_active and not locked:
        emit("")
        emit("Replay complete: amber warning fired but the soft peak did not "
             "confirm within the window.")
    else:
        emit("")
        emit("Replay complete: event locked.")

    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print(f"\n[arka] alert log written to {log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
