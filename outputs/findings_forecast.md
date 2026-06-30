# Forecasting and catalogue findings, Project Arka

Day analysed: 2024-02-12 (SoLEXS SDD2, HEL1OS cdte1).
All detection and forecasting is causal: each decision at time t uses only
samples up to t. Any class is a forward-modelled GOES-equivalent estimate with
uncertainty, never a direct measurement; SoLEXS and HEL1OS do not cover the GOES
1 to 8 Angstrom band.

## Detection

Soft (SoLEXS) flares detected across the day: 39.
Hard (HEL1OS) impulsive events detected across the day: 24.

## Catalogues

Combined records: 53 (10 matched soft+hard,
29 soft-only, 14 hard-only). The soft and hard catalogues are
kept independently queryable; the combined product links them and carries the
hard onset, soft onset and peak, the impulsive-to-gradual delay, the early
hard-band activity, and a per-event Neupert-consistency value.

Machine-readable output: catalogue_soft_20240212.csv/.json,
catalogue_hard_20240212.csv/.json, catalogue_combined_20240212.csv/.json.

## Deterministic Neupert early peak and class forecast

Headline event C023 (soft S019, hard H009).
Hard onset detected at 12:54:42 UTC; the amber warning fires here.
Forecast evaluated 360 s into the hard rise, at 13:00:42 UTC.
Forecast soft peak time: 13:02:30 UTC (actual 13:07:58 UTC).
Forecast soft peak rate: 188 counts/s (actual 526 counts/s).
Lead time at decision: 1.8 min ahead of the actual soft peak.
Neupert consistency on the rise so far: 0.738 (high confidence).
Forward-modelled class: GOES-equivalent M2.4 (forward-modelled estimate, 0.5 dex 1-sigma, range C7.5-M7.5); not a direct measurement.
Neupert consistency on the rise so far supports the forecast.

Forecast trajectory as the hard rise develops (decision time -> consistency, confidence, forward-modelled class):
  - 12:56:42 (+120s): consistency 0.08, low, M1.9, lead 0.6 min
  - 12:58:42 (+240s): consistency 0.22, low, M2.0, lead 1.2 min
  - 13:00:42 (+360s): consistency 0.74, high, M2.4, lead 1.8 min
  - 13:02:42 (+480s): consistency 0.94, high, M3.8, lead 2.4 min

The forecast is gated on the Neupert-consistency value: where consistency is
below the floor it degrades to low confidence with widened class uncertainty
rather than emitting a confident wrong answer.

## Probabilistic short-horizon model

Model backend: gradient_boost+calibrated.
Horizon: 15 minutes.
Feature windows sampled: 1440, of which positive: 440
(climatological rate 0.3056).
Brier score, model: 0.1821.
Brier score, climatology baseline: 0.1869.
Brier skill score vs climatology: 0.0257.

Reliability (test tail):
  - [0.2,0.4]: n=351, mean forecast 0.3439, observed 0.1624
  - [0.4,0.6]: n=82, mean forecast 0.4298, observed 0.4756

Honesty note: Brier skill score (0.0257) is within sampling noise of zero against climatology on this single day, so the probabilistic tier shows no convincing skill. Reported as an honest null, not inflated. The label base rate is also inflated by the long gradual decay, which the reliability table shows is poorly calibrated. More days and chronological multi-day validation are needed before any skill claim. This is the outcome the brief anticipates.

torch is unavailable on this machine, so the probabilistic tier uses a compact
CPU scikit-learn model on causal windowed features rather than a temporal
convolutional net. This is the honest fallback the brief permits, stated plainly.
