# Model card — served load forecaster (P05)

Last updated 2026-12-13. Covers `tsforecast.serving` and the service in `tsforecast.api`.

## Model details

| | |
|---|---|
| Task | 24-hour-ahead forecast of household active power (hourly kW), rolling origin |
| Served model | **SARIMA (2,0,1)(1,1,1,24)**, refitted at each request on the last **28 days** of the supplied history |
| Why this model | strongest classical row in the committed backtest: MAE 0.4462 kW, MASE 0.6523 over 329 origins. It needs no checkpoint — the configuration is the artifact — so a clean checkout can serve it |
| Artifact | a 2 kB spec + measured metrics + per-step residual quantiles. No trained weights, no dataset |
| Interval | empirical 80% interval: 10th/90th percentile of `y − ŷ` per horizon step, from the scoring origins. Not a Gaussian assumption |
| Output | 24 values in kW, an 80% interval per step, and the seasonal-naive forecast over the same window as a reference |
| Licence | code MIT; UCI *Individual household electric power consumption* data is public (Hebrail & Berard, 2006–2010). No data or weights are committed |

## Intended use

* Demonstrating a rolling-origin backtest, classical baselines and the honest limit of a 28-day
  SARIMA window on a year of load data.
* Batch demand forecasting where a ~2 s per-request refit is acceptable: nightly planning,
  capacity checks, what-if on a recent history.
* Teaching the difference between an empirical interval and a model-based one.

## Out of scope — do not use it for

* **Real-time control, battery dispatch or trading.** The forecast costs ~2 s per origin and is
  refitted per request; it is not a streaming model, and the 329-origin report shows it is within
  noise of the neural models, not better than them.
* **A different household, a different country, or a different building type.** The series is one
  house in Sceaux, France, 2006–2010, at ~1 kW mean. Units, seasonality and holidays do not
  transfer.
* **Aggregate or grid-level load.** Nothing here was evaluated above one household.
* Capacity decisions without the interval: a point forecast hides the +0.5 kW upper residual that
  the 80% band admits at h=1.

## Data

* UCI Individual household electric power consumption: 2,075,259 minute readings, Dec 2006–Nov
  2010. Cleaned to **34,560 hourly points**: hourly means, gaps of ≤6 h linearly interpolated,
  longer gaps filled from one week earlier, trimmed to whole days. Every count is in
  `reports/kaggle_cpu/data_summary.md`.
* Split: train 22,248 h (2006-12-17 → 2009-06-30), validation 4,416 h (2009-07-01 →
  2009-12-31, neural early stopping only), test 7,896 h (2010).
* Test origins: every midnight of 2010, 329 origins, horizon 24, stride 24 (contiguous,
  non-overlapping forecasts).

## Metrics

Two sets, deliberately kept apart.

**Served subset** — what this artifact measured, using the serving code path (fresh SARIMA fit per
origin, same fallback), on the **first 30 test origins (1–30 January 2010)**:

| model | MAE (kW) | RMSE (kW) | MASE | fallbacks |
|---|---|---|---|---|
| SARIMA (served) | 0.5393 | 0.7588 | 0.7883 | 0 |
| seasonal naive | 0.7635 | 1.0795 | 1.1162 | — |

**Committed full test** — copied unedited from `reports/kaggle_cpu/results.csv`, 329 origins
across the whole of 2010:

| model | MAE (kW) | RMSE (kW) | MASE | ms/origin |
|---|---|---|---|---|
| SARIMA | 0.4462 | 0.6221 | 0.6523 | 1,987 |
| seasonal naive | 0.5541 | 0.8189 | 0.8100 | 0.03 |
| LSTM (3 seeds) | 0.4382 ± 0.0033 | 0.6376 ± 0.0060 | 0.6406 ± 0.0048 | 2.6 |
| Transformer (3 seeds) | 0.4369 ± 0.0000 | 0.6295 ± 0.0055 | 0.6388 ± 0.0001 | 3.4 |

The subset is harder than the year: January is the peak winter month, and the served path refits
every origin while the reported run re-estimated parameters every 7th origin and re-filtered in
between. Both effects push the subset error up, so **0.5393 is not a regression** — it is a
different measurement on a harder slice. The two tables answer different questions and are never
averaged.

## Limitations

* **The neural models are slightly better and the report says it is a tie.** Transformer MAE is
  0.4369 vs SARIMA 0.4462 (−0.0093), and the paired bootstrap CI is [−0.0219, +0.0033] — it spans
  zero at the day level. The seed-averaged transformer does exclude zero (−0.0185,
  [−0.0304, −0.0064]), which is a real if small gain; it is not served because it needs torch and
  a checkpoint.
* **A 28-day window cannot learn annual seasonality.** Holidays and heat waves are invisible.
* **The interval is empirical and per-step, from 30 origins.** The tails are thin; it is an
  80% band measured on January 2010, not a 95% guarantee for other months.
* **Deterministic models run once.** No seed spread is quoted for SARIMA because there is none.
* Anomaly detection in this project is a separate residual detector; the service does not expose
  it.

## Ethical considerations

Household electricity traces reveal occupancy and routine. The served API takes history in the
request body and stores neither the history nor the forecast; logs record counts, peak values and
fallback flags. The UCI dataset is anonymised at the household level (one dwelling) but is still
behavioural data — do not republish raw series.

## Maintenance

* Rebuild: `python scripts/export_model.py --config configs/serve.yaml` (reads the UCI zip,
  ~5 min, 30 SARIMA fits).
* Change the window or the order in `configs/household_power.yaml` and re-run; the artifact stores
  the spec, and `/model` reports it.
* If the interval must be model-based, the honest next step is SARIMAX's own forecast interval,
  measured against these empirical quantiles — not a silent swap.
