# Air Quality Index (AQI) Prediction for Hyderabad

An end-to-end machine learning project on daily air quality and weather data from Hyderabad, India (August 2016 – October 2023): data cleaning, feature engineering, feature selection, a comparison of nine regression models plus a Transformer + CatBoost hybrid, SHAP analysis, and a Streamlit app.

Built as an internship project at IIIT Allahabad.

## Dataset

| Stage | Rows | File |
|---|---:|---|
| Raw | 2,636 | [`HYD Air Quality data.xlsx`](Hyderabad-Air-Quality-Data-main/HYD%20Air%20Quality%20data.xlsx) |
| Cleaned (missing values filled, extreme outliers removed) | 2,189 | [`air_quality_cleaned.csv`](air_quality_cleaned.csv) |
| With engineered features | 2,165 | [`air_quality_featured.csv`](air_quality_featured.csv) |

The models use 48 input features: pollutant and weather readings, AQI lags, rolling statistics, calendar features, wind-direction encoding and interaction terms. The data is daily; the `h` suffix in names such as `AQI_lag_1h` means rows (days), not hours.

## Results

Mean test scores over 5-fold `TimeSeriesSplit` cross-validation, from [`06_final_model_ranking.csv`](06_final_model_ranking.csv).

| Rank | Model | R² | RMSE | MAE | MAPE (%) |
|---:|---|---:|---:|---:|---:|
| 1 | **Extra Trees** | **0.9823** | **5.66** | **2.75** | **4.92** |
| 2 | XGBoost | 0.9800 | 6.22 | 3.38 | 5.36 |
| 3 | LightGBM | 0.9785 | 6.37 | 3.51 | 5.54 |
| 4 | Gradient Boosting | 0.9767 | 6.49 | 2.79 | 5.05 |
| 5 | Random Forest | 0.9762 | 6.63 | 2.94 | 5.09 |
| 6 | HistGradientBoosting | 0.9752 | 6.68 | 3.33 | 5.52 |
| 7 | CatBoost | 0.9406 | 10.43 | 7.77 | 10.38 |
| 8 | Transformer + CatBoost hybrid | 0.9373 | 10.67 | 8.06 | 11.18 |
| 9 | Ridge Regression | 0.6874 | 16.95 | 10.33 | 15.21 |
| 10 | Bayesian Ridge | 0.6839 | 17.03 | 10.40 | 15.33 |

![Model comparison](05_model_comparison_metrics.png)

## How to read these results

- **These scores describe same-day AQI estimation.** The inputs include pollutant readings from the same day, and the rolling mean/std features are computed over windows that include that day's AQI (the target). The scores are therefore optimistic and should not be read as next-day forecasting accuracy. A forecasting version would use only information available before the predicted day.
- **The Streamlit app is a UI prototype.** Its prediction page does not currently respond to the slider values (a scaler is fitted on the single input row), so its predicted AQI should not be used.

## Project files

| Step | Script |
|---|---|
| 1. Clean the data | [`01_data_cleaning.py`](01_data_cleaning.py) |
| 2. Engineer features | [`02_feature_engineering.py`](02_feature_engineering.py) |
| 3. Select / analyse features | [`03_feature_selection_complete.py`](03_feature_selection_complete.py) |
| 4. Train baseline models | [`03_train_baseline_models_simplified.py`](03_train_baseline_models_simplified.py) |
| 4b. Hyperparameter tuning check | [`04_optuna_comparison_test.py`](04_optuna_comparison_test.py) |
| 5. Hybrid model + SHAP | [`05_hybrid_complete.py`](05_hybrid_complete.py) |
| 6. Final comparison and plots | [`06_final_analysis_and_visualization.py`](06_final_analysis_and_visualization.py) |
| App | [`streamlit_aqi_app.py`](streamlit_aqi_app.py) |

Other numbered scripts are earlier experiments. Data, trained models and outputs are kept in the repository root because the scripts load them by filename. Additional write-ups are in [`docs/`](docs/).

## Running it

Use Python 3.11 and run commands from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python 01_data_cleaning.py
python 02_feature_engineering.py
python 03_train_baseline_models_simplified.py
```

Step 5 also needs TensorFlow (not in `requirements.txt`). The app starts with `streamlit run streamlit_aqi_app.py`.

## Tech stack

pandas, NumPy, scikit-learn, XGBoost, LightGBM, CatBoost, TensorFlow/Keras, SHAP, Optuna, Matplotlib, Seaborn, Streamlit

## References

[`references/`](references/) contains third-party papers and code studied for background. They are the work of their respective authors and are not part of this project's implementation:

- [AirCast](references/AirCast-main/) (see its README and LICENSE)
- [PM2.5-GNN](references/PM2.5-GNN-main/) (see its README and LICENSE)
- Paper PDFs in [`references/`](references/)

## Author

Anjali Singh
