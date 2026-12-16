<div align="center">

# 🌍 Design and Development of an Intelligent Air Quality Prediction Framework

### Summer Internship · Department of Information Technology, IIIT Allahabad
Supervised by **Prof. Manish Kumar** · May – July 2026

[![tests](https://github.com/Anjali845-git/IIITA-Air-Quality-Prediction-Framework/actions/workflows/tests.yml/badge.svg)](https://github.com/Anjali845-git/IIITA-Air-Quality-Prediction-Framework/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28-FF4B4B?logo=streamlit&logoColor=white)

[Report](docs/AQI_Forecasting_Internship_Report_Anjali_Singh.pdf) · [Certificate](docs/IIITA_Internship_Certificate.png) · [Methodology](docs/METHODOLOGY.md)

<img src="figures/app_screenshot.png" alt="Live AQI outlook for Hyderabad with tomorrow's estimate and the cleanest hours" width="820">

</div>

## Overview

An end-to-end machine learning project on seven years of daily air quality and weather data from Hyderabad, India. It compares ten models, tests whether their scores hold up, and turns the data into a **live outlook for tomorrow** that says when the air should be cleanest.

| Question | Answer |
|---|---|
| **How well can ML estimate today's AQI from today's readings?** | Extra Trees is best of 10 models: R² **0.982**, MAE **2.75** |
| **Is that impressive?** | Only partly. AQI is computed from pollutants, and the official formula with just PM2.5 and PM10 gets MAE **1.74** |
| **Is there data leakage?** | A small amount. Removing it moves R² from 0.982 to **0.979** |
| **Can it forecast tomorrow?** | Modestly: R² **0.853**, with RMSE 6% below assuming tomorrow equals today |
| **Is it useful in practice?** | The free live feed gets the AQI category right 20% of the time here. Corrected with this data: **82%** |

## Results

### Same-day estimation

Mean over 5 time-ordered folds ([all metrics](results/06_model_ranking.csv)):

![Comparison of ten models by R² and MAE](figures/06_model_comparison.png)

- Tree ensembles lead, which is common on small tabular datasets.
- The Transformer + CatBoost hybrid ranks 8th and does not improve on plain CatBoost. The added complexity did not pay off.
- Tuning Random Forest with Optuna raised R² by only 0.0004 ([details](results/04b_optuna_check.json)).

### Do the scores hold up?

| Setup | R² | RMSE | MAE |
|---|---:|---:|---:|
| CPCB formula, PM2.5 and PM10 only (no ML) | 0.978 | 5.79 | **1.74** |
| Extra Trees, original features | **0.982** | **5.66** | 2.75 |
| Extra Trees, rolling features from past days only | 0.979 | 6.20 | 3.05 |

### Next-day forecast

Uses station data up to the day before, on 2,446 days with no outliers removed. The last row adds weather for the target day:

| Model | R² | RMSE | MAE |
|---|---:|---:|---:|
| Persistence (tomorrow = today) | 0.835 | 18.14 | 12.41 |
| LightGBM | 0.823 | 18.57 | 13.64 |
| Extra Trees | 0.845 | 17.54 | 12.55 |
| **Extra Trees + tomorrow's weather** | **0.853** | **17.05** | **12.12** |

With weather for the target day, Extra Trees beats persistence on every metric, with lower RMSE in all 5 folds. This uses observed weather, so a real weather forecast would do slightly worse.

![Next-day forecast against recorded AQI](figures/08_next_day_forecast.png)

### Live outlook

Live station history is not freely available without registration, so the app uses Open-Meteo's CAMS feed. That feed reads far too low in Hyderabad, so it is corrected with the recorded data. Tested on 352 later days:

| Method | MAE | Correct category |
|---|---:|---:|
| Live feed, uncorrected | 59.8 | 20% |
| Seasonal average of earlier years | 21.7 | 73% |
| **Live feed, calibrated** | **18.0** | **82%** |

## Streamlit app

| Page | What it shows |
|---|---|
| 🔴 Live outlook | Today, tomorrow and the day after, with an error range, health advice and the cleanest hours to go out |
| 🎯 Predict | Pick a day and a model, adjust readings, and compare the estimate with the recorded AQI and the official formula |
| 📈 Model comparison | All ten models and the validity checks |
| 📅 Next-day forecast | Forecast results against persistence |
| 🔍 Explainability | Feature importance, SHAP and residuals |

## Run it

Requires Python 3.11.

```bash
git clone https://github.com/Anjali845-git/IIITA-Air-Quality-Prediction-Framework.git
cd IIITA-Air-Quality-Prediction-Framework
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

streamlit run streamlit_aqi_app.py
```

<details>
<summary><b>Reproduce the results</b></summary>

Run from the repository root:

```bash
python src/01_data_cleaning.py
python src/02_feature_engineering.py
python src/04_train_models.py
python src/06_model_comparison.py
python src/07_validity_checks.py
python src/08_next_day_forecast.py
python src/09_live_calibration.py   # add --download to refresh Open-Meteo data

pip install pytest && pytest      # tests
```

Optional: `src/03_feature_selection.py` and `src/04b_optuna_check.py` (both slow), and `src/05_hybrid_model.py`, which needs `pip install -r requirements-hybrid.txt`.

</details>

## Structure

```
├── streamlit_aqi_app.py    # Interactive app
├── src/
│   ├── aqi.py                    # CPCB AQI scale and formula
│   ├── 01_data_cleaning.py       # 2,636 raw days → 2,189
│   ├── 02_feature_engineering.py # 48 features, 2,165 days
│   ├── 03_feature_selection.py   # Mutual information, RF, SHAP, RFECV
│   ├── 04_train_models.py        # 9 baseline models
│   ├── 04b_optuna_check.py       # Is tuning worth it?
│   ├── 05_hybrid_model.py        # Transformer encoder + CatBoost
│   ├── 06_model_comparison.py    # Ranking of all 10 models
│   ├── 07_validity_checks.py     # Formula benchmark and leakage test
│   ├── 08_next_day_forecast.py   # Forecast against persistence
│   ├── 09_live_calibration.py    # Corrects the live feed with recorded data
│   └── live.py                   # Live outlook used by the app
├── tests/                  # Run on every push
├── data/  models/  results/  figures/
└── docs/                   # Methodology, report, certificate
```

## Limitations

- The cleaning step behind the same-day models removed nearly all "Poor" and "Very Poor" days, so they are unreliable in severe pollution.
- The data is a single city-level series, and its original provider is not documented.
- The live correction was fitted on 2022–2023 data and is off by up to about 27 AQI points on 80% of days. It is an estimate, not an official reading.
- This is a study project, not a health advisory tool.

[Methodology](docs/METHODOLOGY.md) covers the reasoning, all limitations, and where this repository corrects the internship report.

## Credits

Data: [kkarthiks1/Hyderabad-Air-Quality-Data](https://github.com/kkarthiks1/Hyderabad-Air-Quality-Data). Live and weather data: [Open-Meteo](https://open-meteo.com/) (CC BY 4.0), using CAMS. AQI scale: Central Pollution Control Board, India.

**Anjali Singh** · Summer Intern, IIIT Allahabad (2026)
