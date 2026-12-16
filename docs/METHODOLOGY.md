# Methodology and design decisions

## Data

- **Source:** daily Hyderabad readings from [kkarthiks1/Hyderabad-Air-Quality-Data](https://github.com/kkarthiks1/Hyderabad-Air-Quality-Data) (byte-identical file). That repository states no original provider or licence.
- **Coverage:** 2,636 consecutive days, 9 August 2016 to 27 October 2023; 152 have no AQI.
- **Target:** AQI on India's National AQI (CPCB) scale: Good, Satisfactory, Moderate, Poor, Very Poor, Severe.

## Two separate tasks

| | Same-day estimation | Next-day forecast |
|---|---|---|
| Question | What is today's AQI, given today's readings? | What will tomorrow's AQI be, given what is known today? |
| Scripts | `01` to `07` | `08`, `09` |
| Benchmark to beat | The official AQI formula | Persistence: tomorrow = today |

The internship covered the first task. The validity checks, next-day forecast and live outlook were added afterwards.

## Decisions

**Time-ordered validation.** `TimeSeriesSplit` (5 folds) always trains on the past and tests on later days. A random split would put neighbouring, nearly identical days in both train and test.

**Same-day scores are compared with the formula.** AQI is computed from pollutant readings. The larger of the PM2.5 and PM10 sub-indices alone gives MAE 1.74, against 2.75 for the best model. The models therefore mostly rediscover a known formula, and a high R² here is not evidence of forecasting skill.

**The leakage was measured.** The original rolling features include the current day's AQI. Rebuilding them from previous days changes Extra Trees from R² 0.982 to 0.979, so the leak is real but is not the main reason for the high score.

**The forecast predicts the change from today.** AQI is strongly autocorrelated, so modelling the difference lets the model start from persistence. Features use raw data with no outlier removal, and missing values are imputed using the training fold only. A test checks that altering future values leaves earlier features unchanged.

**The live feed is calibrated per city.** The app has no live station readings, so it cannot run the station-based forecast. It uses Open-Meteo's CAMS model, which is biased in opposite directions in the two cities. Each gets a linear correction on the feed and four weather variables: 440 overlapping days for Hyderabad, and February 2025 to December 2026 for Patna, using 15-minute readings from the Rajbansi Nagar station in the OpenAQ archive averaged by hour. Days with fewer than 18 hours are dropped. Both corrections were chosen over a few alternatives on the same folds used to report their scores, so those scores may be slightly optimistic.

**A linear correction smooths out extremes.** On Patna's 17 tested Poor or worse days it was 123 points too low on average. Instead of hiding this, an uncorrected feed of 200 or more raises an alert and widens the range using errors from such days. The threshold and ranges were set on the same tested days.

**The best-time suggestion was checked on real hourly readings.** In Patna, the feed's cleanest 3 hours between 5 am and 9 pm averaged 33.8 µg/m³ of PM2.5, against 37.2 for the whole period and 47.0 for the worst 3 hours. The feed exaggerates the gap between hours, so the page does not quote its percentages. Always suggesting the same fixed hours does about as well on average. The feed's advantage is small, and the live page mainly adds heat, rain and alerts.

**The calendar is graded on real forecasts.** The scores above come from archived feed values. The calendar instead records each forecast before its day starts and grades it later, so its score cannot be tuned. "Right" means the suggested hours had less recorded PM2.5 than the 5 am to 9 pm average. Days without enough station data are left out of the score and marked as such.

## Limitations

- **Live outlook.** It was tested on archived feed values, and real one or two day ahead values may be less accurate. Patna relies on one station, so other parts of the city may differ. The Hyderabad correction dates from 2022–2023, and its best-time suggestion is unchecked because that data is daily. The check did not include the heat and rain limits, which are simple rules (feels like 37 °C or less, rain chance under 50%).
- **Outlier removal favours ordinary days.** The 3×IQR rule used for the same-day models drops 13 of 14 "Poor" days and both "Very Poor" days. Those models should not be trusted during severe pollution. Thresholds were also computed on the full dataset.
- **Missing readings** were forward- then back-filled in the same-day pipeline.
- **The encoder sees one day at a time.** With a sequence length of 1, attention cannot learn temporal patterns. It acts as a non-linear projection, which is consistent with the hybrid not improving on plain CatBoost.
- **Two of the 48 features are constant** (`hour`, `is_night`) because the data is daily. The `h` in names such as `AQI_lag_1h` means days.
- **Linear models are unstable here.** Ridge has test R² 0.69 with a standard deviation of 0.57 across folds, so its average hides at least one very poor fold.
- **The next-day gain is small:** 6% lower RMSE and 2% lower MAE than persistence, using observed rather than forecast weather.
- **One city-level series.** Results say nothing about other cities or individual monitoring stations.

## Differences from the internship report

The report records the work as completed in 2026. This repository has since been corrected, and where they differ the repository is the current version:

- Scores were regenerated with the pinned library versions. Extra Trees is unchanged at R² 0.982; others move slightly.
- The hybrid model is not seeded. Three runs gave R² between 0.929 and 0.937, always 8th of 10.
- The report says leakage was avoided and calls the task forecasting. The checks above qualify both statements.
- The report and the first version of the app used US AQI category names. The app now uses the CPCB scale.

## Background reading

- Nedungadi et al., [AirCast: Improving Air Pollution Forecasting Through Multi-Variable Data Alignment](https://arxiv.org/abs/2502.17919)
- Wang et al., PM2.5-GNN: A Domain Knowledge Enhanced Graph Neural Network for PM2.5 Forecasting ([code](https://github.com/shuowang-ai/PM2.5-GNN))
