# Known limitations and gaps

This file records what the system does not do, the simplifications it makes, and
the things to be aware of before leaning on it. None of these are defects against
the brief. They are the honest edges of the build, several deliberately left for
later, and they include the honest nulls the brief asks for.

## Now built

The finale stack is implemented and runs end to end on the real 12 February 2024
data:

- Per-band causal onset and flare detection across the whole day, with a slow
  quiescent baseline, an adaptive robust threshold and a CUSUM change detector on
  the soft channel, a separate detector tuned to the spikier hard channel, and
  distinct-peak splitting so a second rise on a decay is not merged.
- Independent soft and hard catalogues and an association layer producing a
  combined record with the hard onset, soft onset and peak, impulsive-to-gradual
  delay, early hard activity and a per-event Neupert-consistency value, written
  as CSV and JSON.
- The deterministic Neupert early peak and class forecast, gated on the per-event
  consistency, with a light early-signature classifier.
- The probabilistic short-horizon model with calibrated output scored against
  climatology (reported as an honest null on one day, see below).
- The causal-replay alerting console.

## Honest nulls and weak results

- Probabilistic tier shows no convincing skill on one day. Against a
  climatological baseline the Brier skill score is within sampling noise of zero.
  This is reported as a null, not inflated. A single archival day has too few
  independent qualifying events, and the positive base rate is further inflated
  by the long gradual decay, which the reliability table shows is poorly
  calibrated. The tier needs multi-day, chronologically split data before any
  skill claim. This is exactly the outcome the brief pre-commits to reporting.
- Deterministic class forecast committed early is a lower bound. Forward-modelling
  the soft peak from the early hard integral necessarily underestimates a flare
  whose later impulsive phase keeps adding flux. The committed early-warning class
  for the M6.6 is M-class but below the eventual sub-class; the running forecast
  refines upward and reaches the correct magnitude as more hard flux accumulates.
  The system is honest that the early commit is a floor, not the final value.
- GOES-equivalent class calibration is a single-point anchor. The log-linear map
  from soft peak counts to GOES-equivalent flux is anchored on this one M6.6
  event with unit slope. It carries an explicit uncertainty in dex, but it is not
  fitted across many events and is not a spectral forward model.

## Still deferred

- A spectral forward model (CHIANTI/chspec above 2.8 keV) to calibrate the soft
  channel to physical flux and synthesise the GOES band properly. The current
  class path is a broadband-counts calibration, not a spectral synthesis.
- Multi-day training and chronological, region-blocked validation of both the
  classifier and the probabilistic tier.
- A temporal convolutional network for the probabilistic tier. torch is not
  available on this machine, so a CPU scikit-learn model on windowed features is
  used instead, stated plainly.
- Any magnetogram or SHARP context channel. Kept out of the X-ray-only core by
  design.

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
- One day, one detector. Verified on 12 February 2024, SoLEXS SDD2 and HEL1OS
  CdTe1. The pipeline is general and now detects dozens of events across the day,
  but everything is from a single day. A real Neupert-breakdown case is now
  surfaced on real data (a same-day event with near-zero consistency in the
  combined catalogue), not only on the synthetic test, but the headline forecast
  result is still one well-behaved M-class event.
- Detection thresholds are tuned, not learnt. The per-band detector parameters in
  the config are chosen to give sensible counts on this day. They are not yet
  validated across many days, and the absolute event count is sensitive to them.
  The long gradual decay is split into several soft events by the distinct-peak
  rule, which is defensible but inflates the soft count and the probabilistic
  base rate.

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

In rough priority order.

1. Multi-day data. Run across many flare-rich days with a chronological,
   region-blocked split, so the probabilistic tier and the classifier can be
   validated rather than demonstrated, and so the lead-time distribution and the
   detection rates by class (B/C versus M/X) are real.
2. Calibrate the soft channel to physical flux with a spectral forward model
   above 2.8 keV, so the GOES-equivalent class is a proper synthesis with
   propagated uncertainty rather than a single-point counts calibration.
3. Learn the detection thresholds and the deterministic projection constants from
   data rather than tuning them, and report a lead-time distribution.
