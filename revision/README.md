# Revision Calibration and Scheduling Reproduction

The archived revision analyses compare delay aware and periodic station
reference access and compare full device updates with shared and private offset
corrections on the same station requests. The first-transfer register covers
39 physical devices. The paired outcomes include 33 devices with 15,885 scored
device hours. With the delay aware calendar, full updating reduces the
geometric mean device RMSE by 20.1% versus the shared offset. Retrospective
comparisons of calibration policies and prearrival forecasts are separate tests.
The latter do not establish reliable device-level selection for new deployments.

## Verify the archived scores

Use Python 3.12 and install the repository's requirements_figures.txt. From this
directory run:

    python -B verify_revision.py

The verifier recomputes the original QUANT 72 hour headline means from the 18
paired device rows. It checks the external transfer ledger and pooled effects,
regenerates the crossed comparison and concurrent pair tables, audits access,
and checks the two restricted Kalman filters against their saved losses.

D denotes the delay aware 240 hour horizon and P denotes periodic reference
access. Both calendars use a 72 hour release delay for the paired transfer
comparison. The Parquet files under qualification contain selected squared
errors, validity counts and reference request indicators. The paired_update
and kalman_controls tables give units, device and outcome detail. See their
README files for interpretation. The summaries preserve device-specific native
units and use unitless error ratios for comparisons across archives.

## Replay from source measurements

The offline check works with the derived release tables. Analyses that refit
models or rerun acquisition from the original observations require the article's
separate Supplementary Material and the upstream measurements listed there.
The README files alongside the individual analysis scripts include the
commands and prerequisites for the full supplementary layout. Use the complete
original QUANT numerical archive linked from the repository README for analyses
that read its frozen predictions, prepared data or original calendars.

The original measurement releases retain their source attribution and terms.
Device, time and station identifiers are supplied to match the study's scoring
and requests to the source records. Squared errors and error summaries were
calculated for this study from the following measurements:

- QUANT, Diez et al., CC BY 4.0. https://doi.org/10.5281/zenodo.10775692
- SensEURCity v3, Yatkin et al., CC BY 4.0. https://doi.org/10.5281/zenodo.17858205
- Rouen, Bobbia and Thulliez, CC BY 4.0. https://doi.org/10.17632/82dnstrd93.1
- TURDATA, Tesařová et al., CC BY 4.0. https://doi.org/10.5281/zenodo.23959989
- California, Vikram et al., UC Regents terms and US EPA AirData hourly NO2.
  See external_calibration/california/CALIFORNIA_DATA_NOTE.md and its source
  terms for details. https://doi.org/10.5194/amt-12-4211-2019

The repository's MIT licence applies to the author-written software and
documentation. Measurement records remain with their providers.

