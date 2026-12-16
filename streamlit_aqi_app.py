"""Streamlit app: explore AQI predictions for Hyderabad with the trained models."""
import pickle
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="Hyderabad AQI Prediction", page_icon="🌍", layout="wide")

MODEL_FILES = {
    "Extra Trees": "extra_trees",
    "XGBoost": "xgboost",
    "LightGBM": "lightgbm",
    "Random Forest": "random_forest",
    "Gradient Boosting": "gradient_boosting",
    "CatBoost": "catboost",
}

# label, dataset column, step
SLIDERS = [
    ("PM2.5 (μg/m³)", "PM2.5 (ug/m3)", 1.0),
    ("PM10 (μg/m³)", "PM10 (ug/m3)", 1.0),
    ("NO₂ (μg/m³)", "NO2 (ug/m3)", 1.0),
    ("SO₂ (μg/m³)", "SO2 (ug/m3)", 0.5),
    ("CO (mg/m³)", "CO (mg/m3)", 0.05),
    ("Ozone (μg/m³)", "Ozone (ug/m3)", 1.0),
    ("NH₃ (μg/m³)", "NH3 (ug/m3)", 1.0),
    ("Temperature (°C)", "Temp (degree C)", 0.5),
    ("Humidity (%)", "RH (%)", 1.0),
    ("Wind speed (m/s)", "WS (m/s)", 0.1),
    ("Pressure (mmHg)", "BP (mmHg)", 1.0),
    ("Rainfall (mm)", "RF (mm)", 0.5),
]


@st.cache_resource
def load_models():
    models = {}
    for name, slug in MODEL_FILES.items():
        with open(ROOT / "models" / f"model_baseline_{slug}.pkl", "rb") as f:
            models[name] = pickle.load(f)
    return models


@st.cache_resource
def load_data():
    """Return features, metadata, the training scaler and the held-out row numbers."""
    df = pd.read_csv(ROOT / "data/processed/air_quality_featured.csv", parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    X = df.drop(columns=["AQI", "AQI Category", "Date", "season"])
    # The saved models were last fitted on the final TimeSeriesSplit fold,
    # so the scaler must be fitted on that same training window.
    train_idx, test_idx = list(TimeSeriesSplit(n_splits=5).split(X))[-1]
    scaler = StandardScaler().fit(X.iloc[train_idx])
    return X, df[["Date", "AQI"]], scaler, list(test_idx)


def category(aqi):
    for limit, label in [(50, "Good"), (100, "Moderate"),
                         (150, "Unhealthy for Sensitive Groups"), (200, "Unhealthy")]:
        if aqi <= limit:
            return label
    return "Very Unhealthy"


def scale_figure(aqi):
    fig, ax = plt.subplots(figsize=(12, 1.6))
    top = max(300, aqi + 20)
    edges = [0, 50, 100, 150, 200, top]
    colors = ["#2e9e44", "#f2cf3a", "#f28c28", "#d7301f", "#7f0000"]
    for start, end, color in zip(edges, edges[1:], colors):
        ax.barh(0, end - start, left=start, height=0.3, color=color)
    ax.axvline(aqi, color="#1f4fbf", linestyle="--", linewidth=2.5, label=f"Prediction: {aqi:.1f}")
    ax.set(xlim=(0, top), xlabel="AQI", yticks=[])
    ax.legend(loc="upper right")
    return fig


def page_predict():
    st.header("Predict AQI")
    st.caption("Pick a day from the held-out period, then change its readings to see how the "
               "estimate responds. Lag, rolling and other features come from the selected day.")
    models = load_models()
    X, meta, scaler, test_idx = load_data()

    c1, c2 = st.columns(2)
    model_name = c1.selectbox("Model", list(models))
    days = {meta.at[j, "Date"].strftime("%d %b %Y"): j for j in test_idx}
    i = days[c2.selectbox("Day", list(days), index=len(days) // 2)]
    row = X.iloc[[i]].astype(float).copy()

    st.subheader("Readings")
    cols = st.columns(3)
    for n, (label, col, step) in enumerate(SLIDERS):
        start = float(row[col].iloc[0])
        low, high = min(float(X[col].min()), start), max(float(X[col].max()), start)
        row[col] = cols[n % 3].slider(label, low, high, start, step=step, key=f"{col}|{i}")

    row["PM25_PM10_ratio"] = row["PM2.5 (ug/m3)"] / (row["PM10 (ug/m3)"] + 0.001)
    row["Temp_Humidity_interaction"] = row["Temp (degree C)"] * row["RH (%)"]
    row["Wind_Pressure_interaction"] = row["WS (m/s)"] * row["BP (mmHg)"]

    prediction = float(models[model_name].predict(scaler.transform(row))[0])
    actual = float(meta.at[i, "AQI"])

    st.subheader("Result")
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted AQI", f"{prediction:.1f}")
    m2.metric("Recorded AQI that day", f"{actual:.0f}")
    m3.metric("Predicted category", category(prediction))
    fig = scale_figure(prediction)
    st.pyplot(fig)
    plt.close(fig)
    st.info("This is same-day estimation: some input features are computed using that day's AQI. "
            "It is a demonstration and not a health advisory or a next-day forecast.")


def page_comparison():
    st.header("Model comparison")
    ranking = pd.read_csv(ROOT / "results/06_final_model_ranking.csv")
    st.dataframe(ranking.round(4), use_container_width=True, hide_index=True)
    c1, c2 = st.columns(2)
    for box, metric, color in [(c1, "Test R²", "#2a788e"), (c2, "RMSE", "#d1495b")]:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(ranking["Model"], ranking[metric], color=color)
        ax.invert_yaxis()
        ax.set_xlabel(metric)
        fig.tight_layout()
        box.pyplot(fig)
        plt.close(fig)


def page_dashboard():
    st.header("Analysis dashboard")
    for title, name in [("Model comparison", "06_comprehensive_model_comparison.png"),
                        ("Actual vs predicted (hybrid model)", "06_forecast_visualization.png"),
                        ("Residual analysis (hybrid model)", "05_residual_analysis.png"),
                        ("SHAP feature importance (hybrid model)", "05_shap_feature_importance.png")]:
        st.subheader(title)
        st.image(str(ROOT / "figures" / name), use_column_width=True)


def page_about():
    st.header("About this project")
    st.markdown("""
An end-to-end machine learning project on daily air quality and weather data from
Hyderabad, India (August 2016 – October 2023).

- **Data:** 2,165 days with 48 input features
- **Models:** 9 regression models and a Transformer + CatBoost hybrid
- **Validation:** 5-fold `TimeSeriesSplit`
- **Best model:** Extra Trees (mean test R² 0.9823, RMSE 5.66, MAE 2.75)

The rolling features include the same day's AQI, so these scores describe same-day
estimation and are optimistic as a measure of forecasting.
""")


st.title("🌍 Hyderabad Air Quality Index")
PAGES = {"🎯 Predict": page_predict, "📈 Model Comparison": page_comparison,
         "📊 Dashboard": page_dashboard, "📋 About": page_about}
PAGES[st.sidebar.radio("Navigation", list(PAGES))]()
