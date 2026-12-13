# Kalman controls on matched reference calendars

This post hoc analysis tests two calibration restrictions on the 33 evaluable first transfers. It uses 15,885 matched device hours at 19 destinations. The data had already been analysed when these controls were proposed. Neither the forecasts nor the schedules are selected again.

## What changes in each control

The full filter estimates an intercept, three slopes (sensor signal, temperature and relative humidity) and an autoregressive residual. Its source fit uses the first 336 hours. The initial residual mean is zero at the destination.

* `frozen_slopes` keeps the source estimates of all three slopes fixed. Their rows and columns in the initial covariance and their process variances are zero. The intercept and residual still update.
* `zero_coefficient_noise` retains all initial coefficient uncertainties but sets the process variances of the intercept and three slopes to zero. The coefficients can still be learned recursively. The residual retains its original dynamics.

D denotes the archived delay aware calendar and P the periodic calendar. Each control receives the same events as the full filter on its own calendar. Booked hours with no usable reference provide no update. A device also needs sensor input at the measured hour. A reference recorded at hour u is assimilated after issuance at u + 72 and can first affect the output at u + 73. The implementation advances the event state one step at a time and propagates the residual mean analytically to the hour of issuance. It reproduces both original full filter loss streams before the restricted fits are reported. Scoring uses destination ages 168 through 671 on the archived device and channel masks.

## Reproduction

Use the Python environment described in the adjacent `qualification/README.md`. Commands below start in `kalman_controls`. The first command checks the saved restricted losses against the original scoring keys, then recomputes all device errors, counts, effects and intervals. It needs no raw panel.

```sh
python -B matched_filters.py
```

For a full replay first rebuild the California panel as described in `../external_calibration/california/CALIFORNIA_DATA_NOTE.md`. Supply its local file path in both commands below. The first command prepares the four source prefixes and verifies the preceding transfer analysis. If that step has already run, use its existing `reconstructed_inputs` directory in the second command. Each output directory must be new.

```sh
python -B ../qualification/reproduce_individual.py --california PATH_TO_HOURLY_PARQUET --out work/refit
python -B matched_filters.py --california PATH_TO_HOURLY_PARQUET --rebuilt work/refit/reconstructed_inputs --out work/replay
```

The analysis checks the original input digests, calendar budgets, channel counts and 31,770 full model squared errors across both calendars. The tolerance on hourly squared error is 1e-8 absolute plus 1e-8 relative. The replay writes only paired losses and summaries. The California observations and their source prefixes remain local.

## Output and interpretation

* `results/losses.parquet` holds the four restricted squared errors keyed by forecast row and time, with one row per device hour. Full losses are read from `../qualification/individual_external/transport_field/hourly_losses.parquet`.
* `results/device_rmse.csv` reports paired errors in the native reference units of each archive. The first transfer of each physical device contributes one row.
* `results/summary.csv` reports 100 times one minus the geometric mean of the full to restricted device RMSE ratios. Positive values favor the full filter. A tie requires an absolute log ratio no greater than 1e-10. Intervals use the percentile limits of 5,000 resamples of archive and destination combinations with replacement, with equal weighting of devices within each draw and seed 20261127. These descriptive intervals do not account for multiple exploratory comparisons. California and Rouen each have only two destination clusters.

On D, full updating lowered geometric mean RMSE by 13.53% relative to the frozen slopes and by 3.42% relative to zero coefficient process noise. The corresponding estimates on P were 10.76% and 6.57%. The D interval for the second contrast spans zero. Both comparisons vary across archives. California favored the frozen slopes on average on both calendars. The contrasts test restrictions on the fitted response and its evolution. Their magnitudes are not additive.
