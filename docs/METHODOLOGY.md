# Methodology and design decisions

## Data

- **Source:** daily Hyderabad readings from [kkarthiks1/Hyderabad-Air-Quality-Data](https://github.com/kkarthiks1/Hyderabad-Air-Quality-Data) (byte-identical file). That repository states no original provider or licence.
- **Coverage:** 2,636 consecutive days, 9 August 2016 to 27 October 2023; 152 have no AQI.
- **Target:** AQI on India's National AQI (CPCB) scale: Good, Satisfactory, Moderate, Poor, Very Poor, Severe.

## Two separate tasks

| | Same-day estimation | Next-day forecast |
|---|---|---|
| Question | What is today's AQI, given today's readings? | What will tomorrow's AQI be, given what is known today? |
| Scripts | `01` to `07` | `08` |
| Benchmark to beat | The official AQI formula | Persistence: tomorrow = today |

The internship covered the first task. The validity checks and the next-day forecast were added afterwards.

## Decisions

**Time-ordered validation.** `TimeSeriesSplit` (5 folds) always trains on the past and tests on later days. A random split would put neighbouring, nearly identical days in both train and test.

**Same-day scores are compared with the formula.** AQI is computed from pollutant readings. The larger of the PM2.5 and PM10 sub-indices alone gives MAE 1.74, against 2.75 for the best model. The models therefore mostly rediscover a known formula, and a high R² here is not evidence of forecasting skill.

**The leakage was measured.** The original rolling features include the current day's AQI. Rebuilding them from previous days changes Extra Trees from R² 0.982 to 0.979, so the leak is real but is not the main reason for the high score.

**The forecast predicts the change from today.** AQI is strongly autocorrelated, so modelling the difference lets the model start from persistence. Features use raw data with no outlier removal, and missing values are imputed using the training fold only. A test checks that altering future values leaves earlier features unchanged.

## Limitations

- **Outlier removal favours ordinary days.** The 3×IQR rule used for the same-day models drops 13 of 14 "Poor" days and both "Very Poor" days. Those models should not be trusted during severe pollution. Thresholds were also computed on the full dataset.
- **Missing readings** were forward- then back-filled in the same-day pipeline.
- **The encoder sees one day at a time.** With a sequence length of 1, attention cannot learn temporal patterns. It acts as a non-linear projection, which is consistent with the hybrid not improving on plain CatBoost.
- **Two of the 48 features are constant** (`hour`, `is_night`) because the data is daily. The `h` in names such as `AQI_lag_1h` means days.
- **Linear models are unstable here.** Ridge has test R² 0.69 with a standard deviation of 0.57 across folds, so its average hides at least one very poor fold.
- **The next-day gain is small:** about 3% lower RMSE than persistence, with no improvement in MAE.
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
