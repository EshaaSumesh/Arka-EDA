# Project Arka

Combined soft and hard X-ray flare detection, catalogues and forecasting from Aditya-L1, for Bharatiya Antariksh Hackathon 2026, problem statement 15. It reads real flare-rich days of SoLEXS (soft, SDD2) and HEL1OS (hard) Level-1 data, aligns the two channels, and on top of the verified Neupert signature it runs the full stack the concept note describes: per-band causal onset detection, separate-plus-associated catalogues, a deterministic Neupert early peak and class forecast, a probabilistic short-horizon model, and a causal-replay alerting console.

The repository grew from an EDA prototype (the Neupert measurement on one day) into the finale stack. The EDA entry point still exists and still runs.

## What it does

1. Reads SoLEXS SDD2 Level-1 light curve (FITS, `RATE` extension, `TIME` in Unix seconds and `COUNTS`) and applies the GTI.
2. Reads HEL1OS Level-1 hard X-ray light curves per detector (`MJD`, `CTR` count rate), merges the day's observation windows, and marks duty-cycle gaps rather than interpolating across them.
3. Resamples both channels onto one common one-second grid and works in log flux.
4. Measures the lead time between the hard impulsive peak and the soft peak, and a Neupert-consistency number, the correlation between the causal cumulative integral of the hard flux and the observed soft rise. Neupert is measured, never assumed.
5. Detects flares causally in each band, builds independent soft and hard catalogues and an associated combined catalogue, forecasts the soft peak and a forward-modelled GOES-equivalent class from the early hard rise, scores a probabilistic short-horizon model against climatology, and streams the day causally through an alerting console.
6. Optionally cross-references GOES XRS for context only. It is network gated and the pipeline runs fully offline without it.

## Finale capabilities

All detection and forecasting is causal: every decision at time t uses only samples up to t. Any class is a forward-modelled GOES-equivalent estimate with uncertainty, never a direct measurement, because SoLEXS and HEL1OS do not cover the GOES 1 to 8 Angstrom band.

### Per-band onset and flare detection, `src/arka/detect/`

The soft detector tracks a slowly varying quiescent baseline (rolling median), an adaptive robust threshold and a CUSUM change detector, so faint B and C rises are caught beside strong M and X events. Distinct soft peaks are kept as distinct flares: a second rise on a long decay is split off rather than merged. The hard detector is tuned to the spikier impulsive HEL1OS signal and to its duty-cycle gaps. An online streaming variant (`detect/online.py`) drives the replay console.

### Separate-plus-associated catalogues, `src/arka/catalogue/`

An independent soft catalogue and an independent hard catalogue, each with onset, peak, peak rate, duration and trigger, plus an association layer that links matched soft and hard events in time. The combined record carries the hard onset, the soft onset and peak, the impulsive-to-gradual delay, the early hard-band activity, and a per-event Neupert-consistency value. That last column surfaces the flares where the thermal and non-thermal energetics disagree. All three products are written as CSV and JSON.

### Deterministic Neupert early peak and class forecast, `src/arka/forecast/`

The moment the impulsive hard rise is detected, the running causal time-integral of the hard flux (the Neupert proxy) projects the soft peak time and magnitude ahead of the peak, and from the projected soft peak a forward-modelled GOES-equivalent class with uncertainty. The forecast is gated on the per-event Neupert consistency: below the floor it degrades to low confidence with widened uncertainty rather than emitting a confident wrong answer. A light classifier maps the early impulsive signature to a B/C/M/X bucket.

### Probabilistic short-horizon model, `src/arka/forecast/`

The probability of a flare of at least a target class within the next N minutes (default 15), from causal rolling-window features over both channels: soft rise rate and curvature, hard microburst rate, evolving band hardness ratio, and Neupert residual. torch is not available on this machine, so this tier uses a compact CPU scikit-learn model (gradient boosting or logistic regression) on the windowed features, the honest fallback the brief permits. Output is a calibrated probability scored against a climatological baseline with the Brier score, Brier skill score and a reliability table. On a single day it reports an honest null (see `LIMITATIONS.md`).

### Causal-replay alerting console, `scripts/replay_console.py`

There is no live feed, so the console streams the archival day causally, exposing only past and present samples. It fires an amber early warning when the impulsive hard rise is detected, prints the forward-modelled forecast peak and class with a lead-time countdown that refines each step, commits the forecast once the Neupert consistency is strong, and locks the entry when the soft peak confirms.

## Data

The pipeline expects the real PRADAN files. The provided `configs/day.yaml` points at the 12 February 2024 M-class flare data already extracted alongside this repository:

- SoLEXS SDD2 `.lc.gz` and `.gti.gz` under `../PS 15 data/AL1_SLX_L1_20240212_v1.0/SDD2/`.
- HEL1OS Level-1 observation windows under `../HEL1OS_clean/2024/02/12/`.

PRADAN cannot be scripted, so for any other day the human supplies the files and updates the config. Data is FITS read with astropy. It is not CDF.

## Setup

```bash
cd arka
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt        # add: pip install ".[goes]" for the GOES fetch
```

## Run

The EDA (Neupert measurement, two figures, findings):

```bash
python scripts/run_eda.py --config configs/day.yaml
```

The full detection, catalogue and forecasting pipeline:

```bash
python scripts/run_pipeline.py --config configs/day.yaml
```

The causal-replay alerting console:

```bash
python scripts/replay_console.py --config configs/day.yaml
# optional: --speed 0.05 to watch it scroll in near real time
```

On this machine always use the pinned 3.11 venv, for example `./.venv/bin/python scripts/run_pipeline.py --config configs/day.yaml`, because the system python is 3.9 and segfaults importing astropy.

Outputs land in `outputs/`:

- `combined_lightcurve_20240212.png`, soft and hard light curves in log flux with peaks and lead time marked.
- `neupert_overlay_20240212.png`, the cumulative hard integral overlaid on the soft rise.
- `findings.md`, the measured lead time, the Neupert-consistency number, GOES context, and data gotchas.
- `detection_overlay_20240212.png`, per-band detected onsets and peaks over the analysis window.
- `forecast_trajectory_20240212.png`, the forward-modelled class estimate and Neupert consistency sharpening as the hard rise develops.
- `catalogue_soft_20240212.csv/.json`, `catalogue_hard_20240212.csv/.json`, `catalogue_combined_20240212.csv/.json`, the machine-readable catalogues.
- `findings_forecast.md`, the detection counts, catalogue association, deterministic forecast lead and class for the headline event, and the probabilistic skill against climatology.
- `replay_alerts_20240212.log`, the causal-replay alert log.

## Key real-data result, 12 February 2024 (GOES M6.6)

- Detection: 39 soft and 24 hard events across the day. The M6.6 is caught in both bands, soft peak 13:07:58 UTC, hard impulsive peak 13:04 UTC.
- Catalogue: the combined record links the soft and hard M6.6 detections with an impulsive-to-gradual delay of about 13 minutes and a Neupert consistency of 0.98. A separate weak event the same day carries a near-zero consistency, an honest Neupert-breakdown flag.
- Deterministic forecast: evaluated about six minutes into the hard rise it forecasts the soft peak time to within about a minute and a half and a forward-modelled M-class, gaining confidence as the Neupert consistency climbs to 0.98, with a few minutes of lead before the soft peak.
- Probabilistic: an honest null on this single day (Brier skill score within sampling noise of zero against climatology).

## Tests

```bash
pip install ".[dev]"
pytest -q
```

The tests use tiny synthetic FITS files and in-memory fixtures, so they run in a couple of seconds and need no PRADAN data. They cover reader round-trips, GTI dropping, resample alignment, gap preservation, the causal integral, lead-time recovery on a synthetic offset, detection on synthetic injected events (including distinct-peak splitting and a causality check), catalogue association on known overlapping events, deterministic forecast lead and class on a synthetic Neupert case with a degradation and a causality check, probabilistic feature shape and causality, and replay causality (the online detector never uses a future sample).

## Honesty constraints honoured

- FITS via astropy, never CDF or cdflib.
- SDD2 only. SDD1 is not in the public release and saturates at solar maximum.
- Spectral work, where it exists later, ignores below 2.8 keV. This EDA does not compute a class.
- SoLEXS and HEL1OS do not cover the GOES 1 to 8 Angstrom band, so neither reads off a flare class. Any class shown is GOES context only.
- No future samples leak into causal steps. The cumulative hard integral at time t uses only samples up to t.
- Neupert is measured per flare, not assumed.

## Layout

```
arka/
  configs/day.yaml          day, paths, energy bands, detection, catalogue,
                            forecast, probabilistic and replay parameters
  src/arka/
    config.py               config loading and path resolution
    timeseries.py           LightCurve container, MJD and Unix helpers
    io/solexs.py            SoLEXS SDD2 reader and GTI
    io/hel1os.py            HEL1OS reader, window merge, gap marking
    io/goes.py              optional GOES XRS context
    preprocess/align.py     common-grid resampling, regrid, log flux
    neupert.py              cumulative integral, lead time, consistency
    detect/                 causal per-band detection (soft, hard, online)
    catalogue/              soft, hard and combined catalogues, CSV/JSON
    forecast/               deterministic Neupert tier, class map, classifier,
                            features, probabilistic tier
    viz/lightcurve.py       the EDA figures
    viz/forecast.py         detection and forecast figures
  scripts/run_eda.py        EDA entry point
  scripts/run_pipeline.py   full detection, catalogue, forecasting pipeline
  scripts/replay_console.py causal-replay alerting console
  tests/                    fast unit tests
  outputs/                  figures, catalogues, findings, alert log
```

## Still deferred

A spectral forward model (CHIANTI/chspec) to calibrate the soft channel to physical flux and refine the GOES-equivalent class, multi-day chronological training and validation of the probabilistic tier, and any magnetogram or SHARP context channel. See `LIMITATIONS.md`.
