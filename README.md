<div align="center">

# 🌍 Design and Development of an Intelligent Air Quality Prediction Framework

### Internship Work · Department of Information Technology, IIIT Allahabad
Under the supervision of **Prof. Manish Kumar** · May – July 2026

[📄 Internship Report](docs/AQI_Forecasting_Internship_Report_Anjali_Singh.pdf) · [🏅 Certificate](docs/IIITA_Internship_Certificate.png)

End-to-end machine learning on 7 years of daily air quality and weather data, from raw readings to an interactive app.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-006ACC)
![LightGBM](https://img.shields.io/badge/LightGBM-4.5-9ACD32)
![CatBoost](https://img.shields.io/badge/CatBoost-1.2-FFCC00)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28-FF4B4B?logo=streamlit&logoColor=white)

<img src="figures/app_screenshot.png" alt="Streamlit app predicting AQI for a day in Hyderabad" width="850">

</div>

## ✨ Highlights

- **2,165 days** of data (2016–2023) and **48 input features**: pollutants, weather, lags, rolling statistics, calendar and interaction terms
- **10 models compared** with 5-fold time-series cross-validation, including a custom **Transformer + CatBoost hybrid**
- **Best model: Extra Trees**, mean test R² **0.982**, MAE **2.75** AQI points
- **SHAP** explainability, residual analysis and an Optuna tuning check
- **Interactive Streamlit app** to pick a day, change its readings and see the estimate respond

## 🖥️ Streamlit app

An interactive dashboard built with Streamlit on top of the trained models ([`streamlit_aqi_app.py`](streamlit_aqi_app.py)).

| Page | What you can do |
|---|---|
| 🎯 **Predict** | Pick a day and one of 6 models, adjust pollutant and weather readings, and compare the predicted AQI with the recorded one |
| 📈 **Model Comparison** | See all 10 models ranked, with R² and RMSE charts |
| 📊 **Dashboard** | Browse model comparison, actual vs predicted, residual and SHAP plots |
| 📋 **About** | Read a short summary of the data, method and results |

Run it locally (after installing the requirements, see [Quick start](#-quick-start)):

```bash
streamlit run streamlit_aqi_app.py
```

## 📊 Results

Mean test scores across folds ([full table](results/06_final_model_ranking.csv)).

| Rank | Model | R² ↑ | RMSE ↓ | MAE ↓ | MAPE (%) ↓ |
|:---:|---|---:|---:|---:|---:|
| 🥇 | **Extra Trees** | **0.9823** | **5.66** | **2.75** | **4.92** |
| 🥈 | XGBoost | 0.9800 | 6.22 | 3.38 | 5.36 |
| 🥉 | LightGBM | 0.9785 | 6.37 | 3.51 | 5.54 |
| 4 | Gradient Boosting | 0.9767 | 6.49 | 2.79 | 5.05 |
| 5 | Random Forest | 0.9762 | 6.63 | 2.94 | 5.09 |
| 6 | HistGradientBoosting | 0.9752 | 6.68 | 3.33 | 5.52 |
| 7 | CatBoost | 0.9406 | 10.43 | 7.77 | 10.38 |
| 8 | Transformer + CatBoost | 0.9373 | 10.67 | 8.06 | 11.18 |
| 9 | Ridge Regression | 0.6874 | 16.95 | 10.33 | 15.21 |
| 10 | Bayesian Ridge | 0.6839 | 17.03 | 10.40 | 15.33 |

![Model comparison](figures/05_model_comparison_metrics.png)

<details>
<summary><b>More figures: predictions, residuals, SHAP</b></summary>

### Actual vs predicted (hybrid model)
![Actual vs predicted AQI](figures/06_forecast_visualization.png)

### Residual analysis (hybrid model)
![Residual analysis](figures/05_residual_analysis.png)

### SHAP feature importance (hybrid model)
![SHAP feature importance](figures/05_shap_feature_importance.png)

</details>

## 🔄 Pipeline

```mermaid
flowchart LR
    A[Raw data<br>2,636 days] --> B[Cleaning<br>2,189 days]
    B --> C[Feature engineering<br>2,165 days · 48 features]
    C --> D[9 baseline models]
    C --> E[Transformer + CatBoost]
    D --> F[Evaluation + SHAP]
    E --> F
    D --> G[Streamlit app]
```

## 🚀 Quick start

Requires Python 3.11.

```bash
git clone https://github.com/Anjali845-git/IIITA-Air-Quality-Prediction-Framework.git
cd IIITA-Air-Quality-Prediction-Framework

python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

streamlit run streamlit_aqi_app.py
```

To rerun the pipeline, from the repository root:

```bash
python src/01_data_cleaning.py
python src/02_feature_engineering.py
python src/03_train_baseline_models_simplified.py
python src/06_final_analysis_and_visualization.py
```

The hybrid model (`src/05_hybrid_complete.py`) additionally needs TensorFlow.

## 📁 Project structure

```
├── streamlit_aqi_app.py   # Interactive app
├── src/                   # Pipeline scripts, numbered by step
│   └── experiments/       # Earlier approaches and comparisons
├── notebooks/             # Exploration notebooks
├── data/
│   ├── raw/               # Source dataset
│   └── processed/         # Cleaned and engineered datasets
├── models/                # Trained models
├── results/               # Metrics, rankings, reports
├── figures/               # Plots and screenshots
├── docs/                  # Additional write-ups
└── references/            # Third-party papers and code used for background
```

## 📝 Scope and limitations

This is **same-day AQI estimation**. Inputs include that day's pollutant readings, and the rolling features are computed over windows that include that day's AQI, so the scores above are optimistic as a measure of forecasting. A natural next step is a next-day model that uses only information available before the predicted day.

## 🎓 Work at IIIT Allahabad

This project was carried out as a summer internship at the **Department of Information Technology, Indian Institute of Information Technology, Allahabad**, from 22 May to 22 July 2026, under the supervision of **Prof. Manish Kumar**.

- 📄 [Internship report](docs/AQI_Forecasting_Internship_Report_Anjali_Singh.pdf)
- 🏅 [Internship certificate issued by IIIT Allahabad](docs/IIITA_Internship_Certificate.png)

## 📚 References

[`references/`](references/) contains [AirCast](references/AirCast-main/), [PM2.5-GNN](references/PM2.5-GNN-main/) and related papers, studied for background. They are the work of their respective authors.

---

<div align="center">

**Anjali Singh** · Summer Intern, IIIT Allahabad (2026)

</div>
