"""Streamlit app: explore AQI predictions for Hyderabad with the trained models."""
import pickle
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import live  # noqa: E402
from aqi import AQI_LEVELS, category, particulate_aqi  # noqa: E402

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


def scale_figure(aqi):
    fig, ax = plt.subplots(figsize=(12, 1.6))
    top = AQI_LEVELS[-1]
    edges = AQI_LEVELS
    colors = ["#2e9e44", "#a3c853", "#f2cf3a", "#f28c28", "#d7301f", "#7f0000"]
    for start, end, color in zip(edges, edges[1:], colors):
        ax.barh(0, end - start, left=start, height=0.3, color=color)
    ax.axvline(aqi, color="#1f4fbf", linestyle="--", linewidth=2.5, label=f"Prediction: {aqi:.1f}")
    ax.set(xlim=(0, top), xlabel="AQI", yticks=[])
    ax.legend(loc="upper right")
    return fig


@st.cache_data(ttl=3600, show_spinner="Fetching the latest data…")
def load_outlook():
    return live.outlook()


def clock(time):
    return f"{time:%I %p}".lstrip("0")


def page_live():
    st.header("Live outlook for Hyderabad")
    try:
        daily, hourly = load_outlook()
    except Exception:  # network or provider problem: the other pages still work
        daily = pd.DataFrame()
    if len(daily) < 2:
        st.warning("The live data service is not responding. Please try again later.")
        return

    error = live.load_calibration()["error_80"]
    for column, (day, row), name in zip(st.columns(len(daily)), daily.iterrows(),
                                        ["Today", "Tomorrow", "Day after"]):
        column.metric(f"{name}, {day:%d %b}", f"{row['aqi']:.0f}")
        column.markdown(f"**{category(row['aqi'])}**  \nLikely {row['low']:.0f} to {row['high']:.0f}")

    tomorrow = daily.index[1]
    st.subheader("Planning tomorrow")
    st.info(live.ADVICE[category(daily["aqi"].iloc[1])])
    window = live.cleanest_window(hourly, tomorrow)
    if window is not None:
        st.success(f"Cleanest 3 hours between 5 am and 9 pm: "
                   f"**{clock(window)} to {clock(window + pd.Timedelta(hours=3))}**")
    st.caption("Relative PM2.5 level by hour tomorrow (uncorrected model values, so compare hours, not amounts)")
    hours = hourly.loc[str(tomorrow.date()), "pm2_5"]
    st.bar_chart(pd.DataFrame({"Level": hours.to_numpy()}, index=hours.index.hour), height=220)

    st.subheader("How accurate is this?")
    st.markdown(f"The live feed is a global model that reads far below recorded levels in Hyderabad, so it is "
                f"corrected using this project's data. On later days not used for fitting, 80% of errors "
                f"were within ±{error:.0f} AQI points.")
    st.dataframe(pd.read_csv(ROOT / "results/09_live_calibration.csv").round(1),
                 use_container_width=True, hide_index=True)
    st.caption("An estimate, not an official reading or medical advice; the correction was fitted on 2022-2023 "
               "data. For official values see CPCB. Data: Open-Meteo.com (CC BY 4.0), CAMS.")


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
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Predicted AQI", f"{prediction:.1f}")
    m2.metric("Recorded AQI that day", f"{actual:.0f}")
    m3.metric("Category (CPCB)", category(prediction))
    formula = float(particulate_aqi(row["PM2.5 (ug/m3)"].iloc[0], row["PM10 (ug/m3)"].iloc[0]))
    m4.metric("Official formula (PM only)", f"{formula:.1f}")
    fig = scale_figure(prediction)
    st.pyplot(fig)
    plt.close(fig)
    st.info("This is same-day estimation: some input features are computed using that day's AQI. "
            "It is a demonstration and not a health advisory or a next-day forecast.")


def page_comparison():
    st.header("Same-day models")
    ranking = pd.read_csv(ROOT / "results/06_model_ranking.csv")
    st.dataframe(ranking.round(4), use_container_width=True, hide_index=True)
    st.image(str(ROOT / "figures/06_model_comparison.png"), use_column_width=True)
    st.header("How far can these scores be trusted?")
    st.markdown("AQI is calculated from pollutant readings, so the official formula is the "
                "real benchmark for same-day estimation.")
    st.dataframe(pd.read_csv(ROOT / "results/07_validity_checks.csv").round(3),
                 use_container_width=True, hide_index=True)


def page_forecast():
    st.header("Next-day forecast")
    st.markdown("Predicting tomorrow's AQI from past station readings, compared with simply assuming "
                "tomorrow equals today. The weather version uses observed weather for the target day.")
    st.dataframe(pd.read_csv(ROOT / "results/08_next_day_forecast.csv").round(3),
                 use_container_width=True, hide_index=True)
    st.image(str(ROOT / "figures/08_next_day_forecast.png"), use_column_width=True)


def page_explain():
    st.header("What drives the predictions")
    for title, name in [("Feature importance (mutual information, random forest, SHAP)", "03_feature_importance.png"),
                        ("SHAP importance (hybrid model)", "05_shap_feature_importance.png"),
                        ("Residuals (hybrid model)", "05_residual_analysis.png")]:
        st.subheader(title)
        st.image(str(ROOT / "figures" / name), use_column_width=True)


st.title("🌍 Hyderabad Air Quality Index")
PAGES = {"🔴 Live outlook": page_live, "🎯 Predict": page_predict, "📈 Model comparison": page_comparison,
         "📅 Next-day forecast": page_forecast, "🔍 Explainability": page_explain}
PAGES[st.sidebar.radio("Navigation", list(PAGES))]()
