# Known limitations and gaps

This file records what the EDA prototype does not do, the simplifications it
makes, and the things to be aware of before leaning on it. None of these are
defects against the EDA brief. They are the honest edges of an exploratory
data-analysis phase, and several are deliberately left for the thirty-hour
finale build rather than this phase.

## Scope, intentionally out of this phase

These come straight from the concept note and are not built here by design.

- Per-band onset and flare detection. This prototype locates the single dominant
  soft and hard peak in the analysis window, it does not run a full onset
  detector with adaptive thresholds and change-point detection across the day.
- Separate soft and hard catalogues and the association layer that links matched
  events. Not built.
- The Neupert-driven early peak and class forecast, and the light classifier from
  the early impulsive signature to eventual class. Not built.
- The probabilistic short-horizon precursor forecast at the ten to fifteen minute
  horizon. Not built.
- The causal-replay alerting console and demo interface. Not built.
- Any magnetogram or SHARP context channel. Not built, and kept out of the
  X-ray-only core by design.

## Data and physics caveats

- Soft signal is counts, not calibrated flux. The SoLEXS axis is the raw COUNTS
  from the RATE extension, not a physically calibrated flux. Axis labels say log
  flux or counts/s loosely. Timing, shape, lead time and the Neupert correlation
  are unaffected, but the absolute soft values are not science-grade flux.
- No spectral fit, so the 2.8 keV floor is documented but never exercised. The
  brief's rule to ignore below 2.8 keV applies to spectral fitting. This EDA uses
  the broadband light curve only, so the rule is recorded in the config and
  README but no code path enforces it because nothing here fits a spectrum.
- GOES class is a coarse context heuristic. The class letter is derived from the
  peak XRS-B value with no background subtraction. It gives M6.6 correctly here,
  but near a class boundary it could be off by a sub-class. It is context only,
  SoLEXS and HEL1OS do not cover the GOES band and never read off a class.
- Lead time is a single number, not a distribution. The 4.13 minute figure uses a
  thirty second smoother on a spiky HEL1OS signal. It is robust for this clean
  M-class event, but the exact minutes shift slightly with the smoothing window.
  Reporting a full lead-time distribution is finale work.
- Nearest-sample resampling, not flux-conserving rebinning. Both instruments are
  already about one hertz so this is effectively a no-op here, but it is not a
  proper rebin and would matter if the two cadences differed greatly.
- One day, one detector, one flare. Verified on 12 February 2024, SoLEXS SDD2 and
  HEL1OS CdTe1. The pipeline is general, but the result is a single well-behaved
  M-class event. A flare where Neupert breaks down has not been exercised on real
  data, only on the synthetic test.

## Environment and reproducibility

- Python 3.11 is required. The system default python3 on this machine is 3.9 and
  segfaulted importing astropy. The repository only runs under the pinned 3.11
  virtual environment described in the README. Re-runners must use that venv, not
  the system python.
- The GOES cross-reference needs network and the full sunpy extras
  (`pip install ".[goes]"`, which pulls sunpy net and timeseries plus
  mpl-animators, cdflib, h5netcdf, h5py). Without them the pipeline still runs
  fully and simply records that GOES was skipped. The core result does not depend
  on GOES.
- The virtual environment, raw PRADAN data and caches are gitignored. The
  generated figures and findings are committed as the deliverable, but they can
  be regenerated at any time with `python scripts/run_eda.py --config configs/day.yaml`.

## Minor cosmetic items, not bugs

- `src/arka/viz/lightcurve.py` has one f-string with no interpolation, harmless.
- The `data/raw/` directory from the brief skeleton is unused, because the config
  points directly at the already-extracted real data rather than a local copy.

## What would raise confidence next

In rough priority order, if this were taken beyond the EDA phase.

1. Calibrate the soft channel to physical flux, or relabel axes precisely, so the
   numbers are unambiguous for an ISRO jury.
2. Run the pipeline across several flares, including a known Neupert-breakdown
   case, and report the lead-time distribution rather than a single value.
3. Add the per-band onset detector and the separate-plus-associated catalogues,
   the first real step of the finale build.
