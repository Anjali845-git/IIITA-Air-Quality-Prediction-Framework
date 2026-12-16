<div align="center">

# 🌍 Design and Development of an Intelligent Air Quality Prediction Framework

### Summer Internship · Department of Information Technology, IIIT Allahabad
Supervised by **Prof. Manish Kumar** · May – July 2026

[![tests](https://github.com/Anjali845-git/IIITA-Air-Quality-Prediction-Framework/actions/workflows/tests.yml/badge.svg)](https://github.com/Anjali845-git/IIITA-Air-Quality-Prediction-Framework/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28-FF4B4B?logo=streamlit&logoColor=white)

[Report](docs/AQI_Forecasting_Internship_Report_Anjali_Singh.pdf) · [Certificate](docs/IIITA_Internship_Certificate.png) · [Methodology](docs/METHODOLOGY.md)

<img src="figures/app_screenshot.png" alt="Live AQI outlook for Patna with tomorrow's estimate and the best time to go out" width="820">

</div>

## Overview

An end-to-end machine learning project on seven years of daily air quality and weather data from Hyderabad, India. It compares ten models, tests whether their scores hold up, and adds a **live outlook for Patna and Hyderabad** that suggests the best time to go out.

| Question | Answer |
|---|---|
| **How well can ML estimate today's AQI from today's readings?** | Extra Trees is best of 10 models: R² **0.982**, MAE **2.75** |
| **Is that impressive?** | Only partly. AQI is computed from pollutants, and the official formula with just PM2.5 and PM10 gets MAE **1.74** |
| **Is there data leakage?** | A small amount. Removing it moves R² from 0.982 to **0.979** |
| **Can it forecast tomorrow?** | Modestly: R² **0.853**, with RMSE 6% below assuming tomorrow equals today |
| **Is it useful in practice?** | Recorded data lifts a free live feed from 44% to **72%** correct AQI categories in Patna, and from 20% to **82%** in Hyderabad |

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

### Live outlook for Patna and Hyderabad

The free live feed (Open-Meteo, CAMS) is a global model. It reads far too high in Patna and far too low in Hyderabad, and one city's correction does not work in the other, so each has its own, fitted on recorded station data and tested on later days:

| City | Method | MAE | Correct category |
|---|---|---:|---:|
| Patna (450 days) | Uncorrected | 52.5 | 44% |
| | Hyderabad's correction | 42.5 | 43% |
| | **Own correction** | **19.1** | **72%** |
| Hyderabad (352 days) | Uncorrected | 59.8 | 20% |
| | Seasonal average of earlier years | 21.7 | 73% |
| | **Own correction** | **17.5** | **82%** |

**Best time to go out:** the cleanest 3 hours that are not too hot or rainy. At a Patna station, the feed's cleanest hours averaged 9% less PM2.5 than the day's average (13% in winter) and were cleaner on 70% of days (90% in winter).

**Bad-air alert:** the correction underestimates the worst days, so a very high feed raises a warning. In Patna it caught 14 of 17 Poor or worse days, but most warnings (86%) were false alarms.

## Bahar Jaayein? (phone page)

<img src="figures/phone_screenshot.png" alt="Phone page showing the best time to go out in Patna" width="260" align="right">

A small web page in [`docs/`](docs/index.html) that answers one question: *when should I go out?*

- Uses your location, or a city you pick
- Suggests the cleanest hours left today, or tomorrow's
- Warns about bad-air risk, with stricter advice for sensitive people
- Outside the two cities it compares hours but shows no AQI, because the feed is unchecked there

<br clear="right">

## The calendar that grades itself

Most forecasts never tell you when they were wrong. This one does, inside your normal phone calendar, with no app to install:

1. Each day gets an event at the best time to go out in Patna.
2. The forecast is frozen at 5 am, so it cannot be changed afterwards.
3. About three days later, real station readings arrive and the event rewrites itself: ✅ *Right: air was 14% cleaner* or ❌ *Wrong*.

**[See the live scoreboard](https://github.com/Anjali845-git/IIITA-Air-Quality-Prediction-Framework/tree/live)** · Subscribe: `https://raw.githubusercontent.com/Anjali845-git/IIITA-Air-Quality-Prediction-Framework/live/patna.ics`

In Google Calendar on a computer, choose **Other calendars → + → From URL** and paste that link. On an iPhone, use **Calendar → Calendars → Add Calendar → Add Subscription Calendar**.

The score also shows how often simply going out from 1 to 4 PM would have been right, so the forecast has to earn its place. A [scheduled workflow](.github/workflows/calendar.yml) does everything, with no server or API key.

## Streamlit app

| Page | What it shows |
|---|---|
| 🔴 Live outlook | Today, tomorrow and the day after, for Patna or Hyderabad, with an error range, health advice and the best time to go out |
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
python src/09_live_calibration.py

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
│   ├── live.py                   # Live outlook used by the app
│   └── calendar_feed.py          # Self-grading calendar
├── tests/                  # Run on every push
├── data/  models/  results/  figures/
└── docs/                   # Phone page, methodology, report, certificate
```

## Limitations

- The cleaning step behind the same-day models removed nearly all "Poor" and "Very Poor" days, so they are unreliable in severe pollution.
- The data is a single city-level series, and its original provider is not documented.
- Live values are estimates, not official readings. They can badly miss sudden smoke such as Diwali night, and the Hyderabad correction dates from 2022–2023.
- This is a study project, not a health advisory tool.

[Methodology](docs/METHODOLOGY.md) covers the reasoning, all limitations, and where this repository corrects the internship report.

## Credits

Data: [kkarthiks1/Hyderabad-Air-Quality-Data](https://github.com/kkarthiks1/Hyderabad-Air-Quality-Data). Live and weather data: [Open-Meteo](https://open-meteo.com/) (CC BY 4.0), using CAMS. Patna readings: Rajbansi Nagar station (BSPCB, CPCB) through [OpenAQ](https://openaq.org/). AQI scale: Central Pollution Control Board, India.

**Anjali Singh** · Summer Intern, IIIT Allahabad (2026)
