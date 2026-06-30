# EDA findings, Project Arka

Day analysed: 2024-02-12 (SoLEXS SDD2, HEL1OS cdte1).
This is the 12 February 2024 M-class flare, the SoLEXS guide warm-up event.

## Lead time

Hard impulsive peak: 13:03:51 UTC.
Soft peak: 13:07:59 UTC.
Measured hard-to-soft lead time: 4.13 minutes.

The hard X-ray impulsive rise leads the soft X-ray peak on this real Aditya-L1 data.

## Neupert signature

Neupert signature visible: yes.
Consistency number (correlation between the cumulative hard integral and the observed soft rise): 0.808.

This is measured, not assumed. A high value means the integrated hard flux tracks the soft rise, the Neupert behaviour. We report the number rather than asserting the relationship.

## GOES context

sunpy not available, GOES skipped: Could not write to SUNPY_CONFIGDIR="/Users/eshaa.sumesh/Library/Application Support/sunpy"
GOES-equivalent class for context: not retrieved.

Note: SoLEXS and HEL1OS do not cover the GOES 1 to 8 Angstrom band, so neither reads off a class directly. GOES is shown only for context.

## Data coverage and gotchas

Soft channel coverage of analysis window: 100%.
Hard channel coverage of analysis window: 100%.

- HEL1OS has 1 duty-cycle gap(s) between observation windows, marked and not interpolated.

## Figures

- combined_lightcurve_20240212.png: soft and hard light curves in log flux, peaks and lead time marked.
- neupert_overlay_20240212.png: cumulative hard integral overlaid on the soft rise.
