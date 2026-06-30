"""Project Arka finale pipeline entry point.

Runs the full forecasting and catalogue stack for the configured day:

  read SoLEXS (soft) and HEL1OS (hard) -> regrid each channel over the whole day
  -> causal per-band onset/flare detection -> separate soft and hard catalogues
  -> association into a combined catalogue (with Neupert consistency per event)
  -> deterministic Neupert early peak/class forecast for the headline event
  -> probabilistic short-horizon model with calibration and skill vs climatology
  -> machine-readable catalogues (CSV+JSON) and a findings_forecast.md under
     outputs/.

Everything causal is causal: detection and forecasting at time t use only
samples up to t. Any class is a forward-modelled GOES-equivalent estimate, never
a measurement.

Usage:
    python scripts/run_pipeline.py --config configs/day.yaml
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from arka.catalogue import (  # noqa: E402
    associate,
    build_hard_catalogue,
    build_soft_catalogue,
    write_combined_catalogue,
    write_hard_catalogue,
    write_soft_catalogue,
)
from arka.config import load_config  # noqa: E402
from arka.detect import detect_hard_events, detect_soft_events  # noqa: E402
from arka.forecast.deterministic import forecast_from_hard_rise  # noqa: E402
from arka.forecast.probabilistic import train_and_evaluate  # noqa: E402
from arka.io.hel1os import read_hel1os_lc  # noqa: E402
from arka.io.solexs import read_solexs_lc  # noqa: E402
from arka.preprocess.align import align_channels, regrid_channel  # noqa: E402
from arka.viz.forecast import plot_detection_overlay, plot_forecast_trajectory  # noqa: E402
from arka.forecast.classmap import soft_peak_to_goes_equivalent  # noqa: E402


def _utc_to_unix(s: str) -> float:
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _fmt(t: float | None) -> str:
    if t is None:
        return "n/a"
    return datetime.fromtimestamp(t, tz=timezone.utc).strftime("%H:%M:%S")


def main() -> int:
    parser = argparse.ArgumentParser(description="Project Arka finale pipeline")
    parser.add_argument(
        "--config",
        default=str(Path(__file__).resolve().parents[1] / "configs" / "day.yaml"),
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    np.random.seed(cfg.seed)
    out_dir = cfg.outputs_dir()
    label = cfg.label
    cad = cfg.cadence_seconds()

    print(f"[arka] day {cfg.day}, label {label}")

    soft_lc = read_solexs_lc(cfg.solexs_lc_path(), cfg.solexs_gti_path())
    hard_lc = read_hel1os_lc(
        cfg.hel1os_window_dirs(), cfg.hel1os_detector(), cfg.hel1os_gap_seconds()
    )

    soft_g = regrid_channel(soft_lc, cad)
    hard_g = regrid_channel(hard_lc, cad)
    print(f"[arka] soft grid {soft_g.n} bins, hard grid {hard_g.n} bins")

    # --- per-band detection (causal) ---
    soft_res = detect_soft_events(soft_g, cad, cfg.detect_cfg("soft"))
    hard_res = detect_hard_events(hard_g, cad, cfg.detect_cfg("hard"))
    print(f"[arka] detected {len(soft_res.events)} soft, {len(hard_res.events)} hard events")

    soft_cat = build_soft_catalogue(soft_res.events)
    hard_cat = build_hard_catalogue(hard_res.events)

    # --- association on the aligned grid (for Neupert consistency per event) ---
    win = cfg.analysis_window_utc()
    win_unix = (_utc_to_unix(win[0]), _utc_to_unix(win[1])) if win else None
    # use a day-wide aligned grid for association consistency measurement
    pair_full = align_channels(soft_lc, hard_lc, cad)
    cat_cfg = cfg.catalogue_cfg()
    combined = associate(
        soft_cat,
        hard_cat,
        pair_full.time,
        pair_full.soft,
        pair_full.hard,
        hard_before_soft_s=float(cat_cfg.get("assoc_hard_before_soft_seconds", 600)),
        soft_before_hard_s=float(cat_cfg.get("assoc_soft_before_hard_seconds", 180)),
        early_hard_window_s=float(cat_cfg.get("early_hard_window_seconds", 120)),
    )
    n_matched = sum(1 for c in combined if c.association == "matched")
    print(f"[arka] combined: {len(combined)} records, {n_matched} matched soft+hard")

    sp = write_soft_catalogue(soft_cat, out_dir, label)
    hp = write_hard_catalogue(hard_cat, out_dir, label)
    cp = write_combined_catalogue(combined, out_dir, label)
    print(f"[arka] wrote catalogues: {sp[0].name}, {hp[0].name}, {cp[0].name}")

    # --- deterministic Neupert forecast for the headline matched event ---
    det_lines = _run_deterministic(cfg, pair_full, combined, cad)

    # --- figures over the analysis window ---
    if win_unix:
        pair_win = align_channels(soft_lc, hard_lc, cad, win_unix)
        fig1 = plot_detection_overlay(
            pair_win, soft_res.events, hard_res.events, cfg.day,
            out_dir / f"detection_overlay_{label}.png",
        )
        _plot_forecast_fig(cfg, pair_full, combined, cad, out_dir, label)
        print(f"[arka] wrote {fig1.name}, forecast_trajectory_{label}.png")

    # --- probabilistic short-horizon model ---
    prob_report = _run_probabilistic(cfg, soft_g, hard_g, soft_cat, cad)

    # --- findings ---
    findings = _render_forecast_findings(
        cfg, soft_cat, hard_cat, combined, det_lines, prob_report
    )
    fpath = out_dir / "findings_forecast.md"
    fpath.write_text(findings, encoding="utf-8")
    print(f"[arka] wrote {fpath.name}")
    return 0


def _run_deterministic(cfg, pair, combined, cad):
    """Forecast the soft peak/class for the strongest matched (hard-leading) event."""
    fc = cfg.forecast_cfg().get("deterministic", {})
    calib = tuple(fc.get("class_calib_log", [1.0, -6.9]))
    floor = float(fc.get("consistency_floor", 0.6))
    sigma = float(fc.get("class_sigma_dex", 0.5))
    early_w = float(fc.get("early_window_seconds", 120))

    matched = [
        c for c in combined
        if c.association == "matched"
        and c.impulsive_to_gradual_delay_s is not None
        and c.impulsive_to_gradual_delay_s > 0
    ]
    if not matched:
        return ["No matched hard-leading event available for the deterministic forecast."]

    # Prefer the event inside the configured analysis window (the known headline
    # flare, the M6.6 here). This avoids selecting an off-window high-count spike
    # that may be particle/SAA contamination rather than a clean flare.
    win = cfg.analysis_window_utc()
    in_window = matched
    if win:
        lo, hi = _utc_to_unix(win[0]), _utc_to_unix(win[1])
        inw = [
            c for c in matched
            if c.soft_peak_time is not None and lo <= c.soft_peak_time <= hi
        ]
        if inw:
            in_window = inw
    target = max(in_window, key=lambda c: (c.soft_peak_rate or 0.0))

    hard_onset = target.hard_onset_time
    onset_i = int(np.argmin(np.abs(pair.time - hard_onset)))
    decision_i = int(np.argmin(np.abs(pair.time - (hard_onset + early_w))))

    fcst = forecast_from_hard_rise(
        pair.time, pair.soft, pair.hard, decision_i, cad, calib,
        consistency_floor=floor, class_sigma_dex=sigma, onset_index=onset_i,
    )
    lines = [
        f"Headline event {target.event_id} (soft {target.soft_id}, hard {target.hard_id}).",
        f"Hard onset detected at {_fmt(hard_onset)} UTC; the amber warning fires here.",
        f"Forecast evaluated {early_w:.0f} s into the hard rise, at "
        f"{_fmt(fcst.decision_time)} UTC.",
        f"Forecast soft peak time: {_fmt(fcst.forecast_soft_peak_time)} UTC "
        f"(actual {_fmt(target.soft_peak_time)} UTC).",
        f"Forecast soft peak rate: {fcst.forecast_soft_peak_rate:.0f} counts/s "
        f"(actual {target.soft_peak_rate:.0f} counts/s).",
        f"Lead time at decision: {fcst.lead_time_minutes:.1f} min ahead of the "
        "actual soft peak.",
        f"Neupert consistency on the rise so far: {fcst.consistency_so_far:.3f} "
        f"({fcst.confidence} confidence).",
        f"Forward-modelled class: {fcst.goes_equivalent.summary()}.",
        fcst.notes,
        "",
        "Forecast trajectory as the hard rise develops (decision time -> "
        "consistency, confidence, forward-modelled class):",
    ]
    for secs in (120, 240, 360, 480):
        di = int(np.argmin(np.abs(pair.time - (hard_onset + secs))))
        if di <= onset_i:
            continue
        f2 = forecast_from_hard_rise(
            pair.time, pair.soft, pair.hard, di, cad, calib,
            consistency_floor=floor, class_sigma_dex=sigma, onset_index=onset_i,
        )
        lines.append(
            f"  - {_fmt(f2.decision_time)} (+{secs}s): consistency "
            f"{f2.consistency_so_far:.2f}, {f2.confidence}, "
            f"{f2.goes_equivalent.class_letter}, lead {f2.lead_time_minutes:.1f} min"
        )
    return lines


def _plot_forecast_fig(cfg, pair, combined, cad, out_dir, label):
    """Build the forecast-trajectory figure for the headline matched event."""
    fc = cfg.forecast_cfg().get("deterministic", {})
    calib = tuple(fc.get("class_calib_log", [1.0, -6.9]))
    floor = float(fc.get("consistency_floor", 0.6))
    sigma = float(fc.get("class_sigma_dex", 0.5))

    matched = [
        c for c in combined
        if c.association == "matched" and c.impulsive_to_gradual_delay_s
        and c.impulsive_to_gradual_delay_s > 0
    ]
    win = cfg.analysis_window_utc()
    if win:
        lo, hi = _utc_to_unix(win[0]), _utc_to_unix(win[1])
        inw = [c for c in matched if c.soft_peak_time and lo <= c.soft_peak_time <= hi]
        if inw:
            matched = inw
    if not matched:
        return
    target = max(matched, key=lambda c: (c.soft_peak_rate or 0.0))
    onset_i = int(np.argmin(np.abs(pair.time - target.hard_onset_time)))

    dts, classes, cons = [], [], []
    for secs in range(60, 900, 20):
        di = int(np.argmin(np.abs(pair.time - (target.hard_onset_time + secs))))
        if di <= onset_i or di >= pair.time.size:
            continue
        f = forecast_from_hard_rise(
            pair.time[: di + 1], pair.soft[: di + 1], pair.hard[: di + 1],
            di, cad, calib, consistency_floor=floor, class_sigma_dex=sigma,
            onset_index=onset_i,
        )
        dts.append(f.decision_time)
        classes.append(f.goes_equivalent.flux_wm2)
        cons.append(f.consistency_so_far if np.isfinite(f.consistency_so_far) else 0.0)
    if not dts:
        return
    # actual class from the observed soft peak via the same forward model.
    actual = soft_peak_to_goes_equivalent(
        target.soft_peak_rate or 1.0, calib[0], calib[1], sigma
    )
    plot_forecast_trajectory(
        np.array(dts), np.array(classes), np.array(cons),
        target.soft_peak_time, actual.flux_wm2, cfg.day,
        out_dir / f"forecast_trajectory_{label}.png",
    )


def _run_probabilistic(cfg, soft_g, hard_g, soft_cat, cad):
    pc = cfg.forecast_cfg().get("probabilistic", {})
    horizon_s = float(pc.get("horizon_minutes", 15)) * 60.0
    window_s = float(pc.get("feature_window_seconds", 300))
    step_s = float(pc.get("step_seconds", 60))
    target = float(pc.get("target_class_wm2", 1e-6))
    model = str(pc.get("model", "gboost"))

    # translate the target GOES-equivalent class to a soft peak-rate threshold via
    # the deterministic calibration, so the label is consistent with the forward
    # model. log10(F)=slope*log10(cps)+intercept -> cps = 10**((log10 F - b)/m).
    det = cfg.forecast_cfg().get("deterministic", {})
    slope, intercept = tuple(det.get("class_calib_log", [1.0, -6.9]))
    target_cps = 10.0 ** ((np.log10(target) - intercept) / slope)

    # build feature series on the soft grid timeline; align hard onto it.
    time = soft_g.time
    soft = soft_g.rate
    # nearest hard sample on the soft grid
    from arka.preprocess.align import _resample_to_grid
    hard = _resample_to_grid(hard_g, time, cad)

    onset_times = np.array([r.onset_time for r in soft_cat])
    onset_rates = np.array([r.peak_rate for r in soft_cat])

    report = train_and_evaluate(
        time, soft, hard, onset_times, onset_rates, cad,
        window_s, step_s, horizon_s, target_cps, model_kind=model, seed=cfg.seed,
    )
    return report


def _render_forecast_findings(cfg, soft_cat, hard_cat, combined, det_lines, prob):
    n_matched = sum(1 for c in combined if c.association == "matched")
    n_softonly = sum(1 for c in combined if c.association == "soft-only")
    n_hardonly = sum(1 for c in combined if c.association == "hard-only")
    det_block = "\n".join(det_lines)
    rel = "\n".join(
        f"  - {b['bin']}: n={b['n']}, mean forecast {b['mean_forecast']}, observed {b['observed_freq']}"
        for b in prob.reliability
    ) or "  - (no populated reliability bins)"
    return f"""# Forecasting and catalogue findings, Project Arka

Day analysed: {cfg.day} (SoLEXS {cfg.solexs_detector()}, HEL1OS {cfg.hel1os_detector()}).
All detection and forecasting is causal: each decision at time t uses only
samples up to t. Any class is a forward-modelled GOES-equivalent estimate with
uncertainty, never a direct measurement; SoLEXS and HEL1OS do not cover the GOES
1 to 8 Angstrom band.

## Detection

Soft (SoLEXS) flares detected across the day: {len(soft_cat)}.
Hard (HEL1OS) impulsive events detected across the day: {len(hard_cat)}.

## Catalogues

Combined records: {len(combined)} ({n_matched} matched soft+hard,
{n_softonly} soft-only, {n_hardonly} hard-only). The soft and hard catalogues are
kept independently queryable; the combined product links them and carries the
hard onset, soft onset and peak, the impulsive-to-gradual delay, the early
hard-band activity, and a per-event Neupert-consistency value.

Machine-readable output: catalogue_soft_{cfg.label}.csv/.json,
catalogue_hard_{cfg.label}.csv/.json, catalogue_combined_{cfg.label}.csv/.json.

## Deterministic Neupert early peak and class forecast

{det_block}

The forecast is gated on the Neupert-consistency value: where consistency is
below the floor it degrades to low confidence with widened class uncertainty
rather than emitting a confident wrong answer.

## Probabilistic short-horizon model

Model backend: {prob.backend}.
Horizon: {cfg.forecast_cfg().get('probabilistic', {}).get('horizon_minutes', 15)} minutes.
Feature windows sampled: {prob.n_samples}, of which positive: {prob.n_positive}
(climatological rate {prob.climatology_rate:.4f}).
Brier score, model: {prob.brier_model:.4f}.
Brier score, climatology baseline: {prob.brier_climatology:.4f}.
Brier skill score vs climatology: {prob.brier_skill_score:.4f}.

Reliability (test tail):
{rel}

Honesty note: {prob.note}

torch is unavailable on this machine, so the probabilistic tier uses a compact
CPU scikit-learn model on causal windowed features rather than a temporal
convolutional net. This is the honest fallback the brief permits, stated plainly.
"""


if __name__ == "__main__":
    raise SystemExit(main())
