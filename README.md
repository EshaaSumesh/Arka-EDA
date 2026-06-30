# Project Arka, EDA prototype

Combined soft and hard X-ray flare analysis from Aditya-L1, for Bharatiya Antariksh Hackathon 2026, problem statement 15. This is the EDA phase only. It reads one real flare-rich day of SoLEXS (soft, SDD2) and HEL1OS (hard) Level-1 data, aligns the two channels, and measures on real data that the hard X-ray impulsive rise leads the soft X-ray peak, the Neupert signature. The full forecasting and catalogue stack is the separate finale build and is not implemented here.

## What it does

1. Reads SoLEXS SDD2 Level-1 light curve (FITS, `RATE` extension, `TIME` in Unix seconds and `COUNTS`) and applies the GTI.
2. Reads HEL1OS Level-1 hard X-ray light curves per detector (`MJD`, `CTR` count rate), merges the day's observation windows, and marks duty-cycle gaps rather than interpolating across them.
3. Resamples both channels onto one common one-second grid over the analysis window and works in log flux.
4. Measures the lead time between the hard impulsive peak and the soft peak, and a Neupert-consistency number, the correlation between the causal cumulative integral of the hard flux and the observed soft rise. Neupert is measured, never assumed.
5. Optionally cross-references GOES XRS for context only. It is network gated and the pipeline runs fully offline without it.
6. Emits two figures and `outputs/findings.md`.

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

```bash
python scripts/run_eda.py --config configs/day.yaml
```

Outputs land in `outputs/`:

- `combined_lightcurve_20240212.png`, soft and hard light curves in log flux with peaks and lead time marked.
- `neupert_overlay_20240212.png`, the cumulative hard integral overlaid on the soft rise.
- `findings.md`, the measured lead time, the Neupert-consistency number, GOES context, and data gotchas.

## Tests

```bash
pip install ".[dev]"
pytest -q
```

The tests use tiny synthetic FITS files and in-memory fixtures, so they run in well under a second and need no PRADAN data. They cover reader round-trips, GTI dropping, resample alignment, gap preservation, the causal integral, and lead-time recovery on a synthetic known offset.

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
  configs/day.yaml        day, paths, energy bands, thresholds
  src/arka/
    config.py             config loading and path resolution
    timeseries.py         LightCurve container, MJD and Unix helpers
    io/solexs.py          SoLEXS SDD2 reader and GTI
    io/hel1os.py          HEL1OS reader, window merge, gap marking
    io/goes.py            optional GOES XRS context
    preprocess/align.py   common-grid resampling and log flux
    neupert.py            cumulative integral, lead time, consistency
    viz/lightcurve.py     the two figures
  scripts/run_eda.py      end-to-end entry point
  tests/                  fast unit tests
  outputs/                figures and findings.md
```

## Next steps, for the finale

Per-band onset detection and separate-plus-associated catalogues, the Neupert-driven early peak and class forecast, the probabilistic short-horizon model, and the causal replay alerting console. None of these are in this EDA prototype by design.
