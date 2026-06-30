# Project Arka: Claude Code run and EDA brief

Context file for Claude Code. Save as CLAUDE.md at the repository root for this phase. This is the immediate, high-value task for BAH 2026 problem statement 15, before the thirty-hour finale. Read this fully before writing code. A fuller finale build brief exists separately, this brief governs the current phase and corrects it where they differ.

## Mission for this phase

Stand up a minimal repository, ingest one real flare-rich day of Aditya-L1 data, plot the combined soft and hard X-ray light curves, and verify with a measurement that the hard X-ray impulsive rise leads the soft X-ray peak on real data. Emit the figures and a short findings file. A separate chat session turns those verified findings into the proposal's backing document. The whole point is that the proposal is then grounded in real observation, which the PS15 mentor said publicly is what makes a submission stand out.

This is not the finale build. Do not build the full forecasting stack. Build only enough to read the real data, plot it, and measure the lead.

## Non-negotiable facts, do not regress these

These come from the official SoLEXS Data Analysis Guide and the PS15 mentor's answers. An agent must not silently undo them.

Data is FITS, OGIP-compliant and gzipped, read with astropy and the official SoLEXS Tools package. It is not CDF. Do not use cdflib.

Work on SDD2. SDD1 is not in the public release and its large aperture saturates during the 2024 solar maximum. SDD2 stays operational across the bright end.

When fitting a spectrum, ignore below 2.8 keV, the response there is not yet reliable.

Class is a GOES 1 to 8 Angstrom convention. SoLEXS and HEL1OS do not cover that band and cannot read off a class. Any SoLEXS-derived class is a forward-modelled GOES-equivalent estimate, never a direct measurement. For this phase you do not need to compute class, but do not write code or comments implying SoLEXS measures it.

Soft and hard are physically different and offset in time. Soft, SoLEXS, is thermal and lags. Hard, HEL1OS, is non-thermal and leads. The Neupert relationship, soft flux behaving like the running time integral of hard flux, is what we are here to verify, and it does not hold for every flare, so report the measurement, do not assume it.

There is no live data feed. Everything is archival. Any streaming is a causal replay of archival data, past and present samples only, never future.

Work in log flux, it spans orders of magnitude.

The GOES catalogue is acceptable ground truth but misses many smaller flares.

## Data the human must supply, flag and do not fabricate

PRADAN cannot be scripted, the human downloads the files. Ask Dinesh to place, under data/raw, one flare-rich 2024 day of SoLEXS Level-1 SDD2 products, the .lc.gz, .pi.gz and .gti.gz files, and the matching HEL1OS Level-1 light curve for the same day. Suggested choices, the 12 February 2024 M6 flare worked through in the SoLEXS guide as a known-good warm-up, and a 2024 X-class day for the stronger signature.

If the PRADAN files are not yet present, do not invent Aditya-L1 data. Fall back to the GOES smoke test below so the pipeline still runs and is ready the moment the files arrive.

## Toolchain

Python 3.11 or later, environment pinned with uv or poetry. astropy for FITS, numpy, pandas, matplotlib. sunpy for the GOES fetch via Fido, on the human's machine where it has network. The official SoLEXS Tools package from PRADAN for the command-line utilities, solexs-genlc and the spectral generators, if needed. No cdflib. Config in yaml, no hardcoded paths or magic numbers. Seed and log any randomness.

## Repository skeleton, minimal

```
arka/
  data/raw/            # human-supplied PRADAN files, gitignored
  configs/             # day, paths, energy ranges, thresholds
  src/arka/
    io/                # solexs reader, hel1os reader, goes fetch
    preprocess/        # gti apply, gaps, common-cadence resample, log flux
    viz/               # combined light-curve plot, neupert overlay
  scripts/             # run_eda.py end to end
  outputs/             # figures and findings.md
  tests/
  CLAUDE.md
  README.md
  pyproject.toml
```

## Tasks, in order

Environment and skeleton first. Stand up the pinned environment and the structure above. Add scripts/run_eda.py as the single entry point that runs the whole thing for the configured day.

GOES smoke test, so something runs before PRADAN files arrive. Fetch a known 2024 flare's GOES XRS curve with sunpy Fido, plot it, confirm the pipeline and plotting work end to end. If sunpy has no network on this machine, ask the human to supply a GOES file and read that instead.

SoLEXS SDD2 reader. Read the Level-1 light curve, the RATE extension with TIME in Unix seconds and COUNTS per second in 2 to 22 keV, using astropy. Read and apply the GTI so only valid intervals are kept. Convert to log flux. Keep the reader behind a single io module so the rest of the code is format-agnostic.

HEL1OS reader. Read the matching Level-1 hard X-ray light curve. Handle duty-cycle gaps explicitly, do not interpolate across a real gap silently, mark it.

Resample and plot. Put both channels on a common time grid and plot them together for the chosen flare, soft and hard, log scale, with onset and peak marked.

Verify the Neupert signature, the core of this phase. Compute the running time integral of the hard channel and overlay it on the soft channel, they should track if Neupert holds. Measure the delay between the hard impulsive peak and the soft peak, that delay is the lead time we claim. Annotate it on the figure. Compute a single Neupert-consistency number, for example the correlation or scaled residual between the integrated hard flux and the observed soft rise, so we can say quantitatively whether this flare obeys the relationship.

Cross-reference GOES. Pull the GOES curve and the NOAA event entry for the same interval, overlay for context, and note the GOES-reported class. Do not derive a SoLEXS class here, just show the cross-reference and, if the timing or amplitude disagrees, note it, since that disagreement is itself a finding.

Emit findings. Write outputs/findings.md with the measured hard-to-soft lead time in minutes, whether the Neupert signature is visible on this flare and its consistency number, the GOES class for context, and any data gotchas hit, saturation, gaps, coverage, which day worked. Save the figures as PNG alongside. This file and the figures are the handoff to the chat session.

## Tests to write

Io round-trip on a small fixture, read and basic-shape checks for the SoLEXS and HEL1OS readers. GTI application, samples outside good intervals are dropped. Resample alignment, the two channels share one grid with no off-by-one. Lead-time measurement on a synthetic case with a known offset, the measured delay matches the injected one within tolerance. Keep tests fast and runnable with one command.

## Things the agent must not do

Do not fabricate or synthesise Aditya-L1 data if PRADAN files are missing, flag it and run the GOES smoke test instead.
Do not use cdflib or treat the data as CDF, it is FITS.
Do not use SDD1, use SDD2.
Do not claim or imply SoLEXS measures flare class.
Do not let future samples into any causal step.
Do not assume Neupert holds, measure it.
Do not hardcode paths, days, energy ranges or thresholds, put them in configs.

## Definition of done for this phase

The pipeline runs end to end from scripts/run_eda.py. For at least one real flare-rich day, the combined soft and hard light curves are plotted, the hard impulsive rise is shown leading the soft peak, the lead time is measured in minutes, and the Neupert-consistency number is computed. outputs/findings.md and the figures are written. Tests pass. The repository never sits in a state where nothing runs.

## Open items for the human, flag these

Supply the PRADAN SDD2 SoLEXS and matching HEL1OS Level-1 files for a chosen flare-rich 2024 day, into data/raw.
Confirm whether this machine has network for the sunpy GOES fetch, or supply a GOES file.
Finale compute, GPU availability and network, decides model size later, not needed for this phase.
