"""Project Arka EDA entry point.

Runs the whole thing for the configured day:
  read SoLEXS SDD2 (soft) and HEL1OS (hard) -> apply GTI, mark gaps ->
  align on a common grid -> measure the Neupert lead time and consistency ->
  optionally cross-reference GOES -> write figures and outputs/findings.md.

Usage:
    python scripts/run_eda.py --config configs/day.yaml
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# Make src/ importable when run as a plain script.
import sys

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from arka.config import load_config  # noqa: E402
from arka.io.goes import fetch_goes_xrs  # noqa: E402
from arka.io.hel1os import read_hel1os_lc  # noqa: E402
from arka.io.solexs import read_solexs_lc  # noqa: E402
from arka.neupert import analyse_neupert  # noqa: E402
from arka.preprocess.align import align_channels  # noqa: E402
from arka.viz.lightcurve import plot_combined_lightcurve, plot_neupert_overlay  # noqa: E402


def _utc_to_unix(s: str) -> float:
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def main() -> int:
    parser = argparse.ArgumentParser(description="Project Arka EDA pipeline")
    parser.add_argument(
        "--config",
        default=str(Path(__file__).resolve().parents[1] / "configs" / "day.yaml"),
        help="Path to the day YAML config",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    np.random.seed(cfg.seed)

    out_dir = cfg.outputs_dir()
    label = cfg.label
    gotchas: list[str] = []

    print(f"[arka] day {cfg.day}, label {label}")

    # --- Soft channel: SoLEXS SDD2 ---
    soft = read_solexs_lc(cfg.solexs_lc_path(), cfg.solexs_gti_path())
    print(f"[arka] SoLEXS: {soft.valid.sum()} valid samples, span {soft.time_span_seconds()/3600:.2f} h")

    # --- Hard channel: HEL1OS, merged windows ---
    hard = read_hel1os_lc(
        cfg.hel1os_window_dirs(), cfg.hel1os_detector(), cfg.hel1os_gap_seconds()
    )
    n_gaps = int(np.sum(~np.isfinite(hard.rate)))
    print(f"[arka] HEL1OS {cfg.hel1os_detector()}: {hard.valid.sum()} valid samples, "
          f"{n_gaps} duty-cycle gap marker(s)")
    if n_gaps:
        gotchas.append(f"HEL1OS has {n_gaps} duty-cycle gap(s) between observation windows, marked and not interpolated.")

    # --- Analysis window around the flare ---
    window_cfg = cfg.raw.get("neupert", {}).get("analysis_window_utc")
    window_unix = None
    if window_cfg:
        window_unix = (_utc_to_unix(window_cfg[0]), _utc_to_unix(window_cfg[1]))

    pair = align_channels(soft, hard, cfg.cadence_seconds(), window_unix)
    print(f"[arka] aligned grid: {pair.n} bins at {pair.cadence:.0f} s cadence")

    soft_cov = np.isfinite(pair.soft).mean()
    hard_cov = np.isfinite(pair.hard).mean()
    if hard_cov < 0.5:
        gotchas.append(f"Hard channel covers only {hard_cov*100:.0f}% of the analysis window (HEL1OS duty cycle).")

    # --- Neupert measurement ---
    smooth_seconds = float(cfg.raw.get("detection", {}).get("smooth_seconds", 30))
    result = analyse_neupert(pair, smooth_seconds=smooth_seconds)
    print(f"[arka] hard peak {datetime.fromtimestamp(result.hard_peak_time, tz=timezone.utc):%H:%M:%S} UTC")
    print(f"[arka] soft peak {datetime.fromtimestamp(result.soft_peak_time, tz=timezone.utc):%H:%M:%S} UTC")
    print(f"[arka] lead time {result.lead_time_minutes:.2f} min, consistency {result.consistency:.3f}")

    # --- Optional GOES cross-reference ---
    goes_note = "GOES cross-reference disabled in config."
    goes_class = "not retrieved"
    goes_cfg = cfg.raw.get("goes", {})
    if goes_cfg.get("enabled", False):
        gres = fetch_goes_xrs(
            cfg.day, tuple(window_cfg) if window_cfg else None, goes_cfg.get("local_file")
        )
        goes_note = gres.note
        if gres.lightcurve is not None:
            gv = gres.lightcurve.rate[np.isfinite(gres.lightcurve.rate)]
            if gv.size:
                goes_class = _goes_class_from_flux(float(np.nanmax(gv)))
    print(f"[arka] GOES: {goes_note}")

    # --- Figures ---
    fig1 = plot_combined_lightcurve(pair, result, cfg.day, out_dir / f"combined_lightcurve_{label}.png")
    fig2 = plot_neupert_overlay(pair, result, cfg.day, out_dir / f"neupert_overlay_{label}.png")
    print(f"[arka] wrote {fig1.name}, {fig2.name}")

    # --- Findings ---
    findings = _render_findings(cfg, result, soft_cov, hard_cov, goes_note, goes_class, gotchas)
    findings_path = out_dir / "findings.md"
    findings_path.write_text(findings, encoding="utf-8")
    print(f"[arka] wrote {findings_path.name}")
    return 0


def _goes_class_from_flux(peak_wm2: float) -> str:
    """Map a GOES XRS-B long-channel peak flux to a class letter, for context only."""
    if peak_wm2 >= 1e-4:
        return f"X{peak_wm2/1e-4:.1f}"
    if peak_wm2 >= 1e-5:
        return f"M{peak_wm2/1e-5:.1f}"
    if peak_wm2 >= 1e-6:
        return f"C{peak_wm2/1e-6:.1f}"
    if peak_wm2 >= 1e-7:
        return f"B{peak_wm2/1e-7:.1f}"
    return f"A{peak_wm2/1e-8:.1f}"


def _render_findings(cfg, result, soft_cov, hard_cov, goes_note, goes_class, gotchas) -> str:
    hp = datetime.fromtimestamp(result.hard_peak_time, tz=timezone.utc)
    sp = datetime.fromtimestamp(result.soft_peak_time, tz=timezone.utc)
    neupert_visible = "yes" if (result.lead_time_seconds > 0 and result.consistency > 0.7) else "partial or no"
    gotcha_lines = "\n".join(f"- {g}" for g in gotchas) if gotchas else "- none of note on this day"
    return f"""# EDA findings, Project Arka

Day analysed: {cfg.day} (SoLEXS {cfg.solexs_detector()}, HEL1OS {cfg.hel1os_detector()}).
This is the 12 February 2024 M-class flare, the SoLEXS guide warm-up event.

## Lead time

Hard impulsive peak: {hp:%H:%M:%S} UTC.
Soft peak: {sp:%H:%M:%S} UTC.
Measured hard-to-soft lead time: {result.lead_time_minutes:.2f} minutes.

The hard X-ray impulsive rise {'leads' if result.lead_time_seconds > 0 else 'does not lead'} the soft X-ray peak on this real Aditya-L1 data.

## Neupert signature

Neupert signature visible: {neupert_visible}.
Consistency number (correlation between the cumulative hard integral and the observed soft rise): {result.consistency:.3f}.

This is measured, not assumed. A high value means the integrated hard flux tracks the soft rise, the Neupert behaviour. We report the number rather than asserting the relationship.

## GOES context

{goes_note}
GOES-equivalent class for context: {goes_class}.

Note: SoLEXS and HEL1OS do not cover the GOES 1 to 8 Angstrom band, so neither reads off a class directly. GOES is shown only for context.

## Data coverage and gotchas

Soft channel coverage of analysis window: {soft_cov*100:.0f}%.
Hard channel coverage of analysis window: {hard_cov*100:.0f}%.

{gotcha_lines}

## Figures

- combined_lightcurve_{cfg.label}.png: soft and hard light curves in log flux, peaks and lead time marked.
- neupert_overlay_{cfg.label}.png: cumulative hard integral overlaid on the soft rise.
"""


if __name__ == "__main__":
    raise SystemExit(main())
