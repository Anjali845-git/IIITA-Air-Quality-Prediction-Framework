"""Forecast tomorrow's AQI from station data up to today, with and without tomorrow's weather.

Built from the raw daily series, so no polluted days are removed as outliers and every
lag is a true calendar lag. Models predict the change from today's AQI and are compared
with persistence ("tomorrow = today"), the baseline any forecast has to beat.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline

RAW = "data/raw/hyderabad_air_quality.xlsx"
WEATHER = "data/external/open_meteo_weather_daily.csv"


def load_raw():
    df = pd.read_excel(RAW).sort_values("Date").reset_index(drop=True)
    df["AQI"] = pd.to_numeric(df["AQI"], errors="coerce")  # missing days hold text
    assert (df["Date"].diff().dropna().dt.days == 1).all(), "expected one row per calendar day"
    return df


def build_features(df):
    """Row t holds information available at the end of day t."""
    aqi = df["AQI"]
    X = df.select_dtypes("number").drop(columns="AQI").copy()
    for lag in (0, 1, 2, 6):
        X[f"AQI_lag_{lag}d"] = aqi.shift(lag)
    for w in (3, 7, 14, 30):
        roll = aqi.rolling(w, min_periods=max(2, w // 2))
        X[f"AQI_mean_{w}d"], X[f"AQI_std_{w}d"] = roll.mean(), roll.std()
    target_day = df["Date"] + pd.Timedelta(days=1)  # tomorrow's calendar is known today
    angle = 2 * np.pi * target_day.dt.dayofyear / 365.25
    X["season_sin"], X["season_cos"] = np.sin(angle), np.cos(angle)
    X["weekday"] = target_day.dt.dayofweek
    return X


def add_target_day_weather(X, df):
    """Add tomorrow's weather. History uses observed weather, i.e. a perfect weather forecast."""
    weather = pd.read_csv(WEATHER, index_col="time", parse_dates=True)
    X = X.copy()
    for col in weather:
        X[f"{col}_today"] = df["Date"].map(weather[col])
        X[f"{col}_tomorrow"] = (df["Date"] + pd.Timedelta(days=1)).map(weather[col])
    return X


def main():
    df = load_raw()
    X, y = build_features(df), df["AQI"].shift(-1)
    X_weather = add_target_day_weather(X, df)
    ok = y.notna() & df["AQI"].notna()
    dates = (df["Date"] + pd.Timedelta(days=1))[ok].reset_index(drop=True)
    X, X_weather, y = (d[ok].reset_index(drop=True) for d in (X, X_weather, y))
    today = X["AQI_lag_0d"]

    def extra_trees():
        return make_pipeline(SimpleImputer(strategy="median"), ExtraTreesRegressor(
            n_estimators=400, min_samples_leaf=5, max_features=0.5, random_state=42, n_jobs=-1))

    models = {
        "Persistence (tomorrow = today)": (None, X),
        "LightGBM": (LGBMRegressor(
            n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=30,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.7, random_state=42,
            n_jobs=4, verbose=-1), X),
        "Extra Trees": (extra_trees(), X),
        "Extra Trees + tomorrow's weather": (extra_trees(), X_weather),
    }
    rows, last = [], {}
    for name, (model, features) in models.items():
        folds = []
        for train, test in TimeSeriesSplit(n_splits=5).split(X):
            pred = today[test]
            if model is not None:
                model.fit(features.iloc[train], y[train] - today[train])
                pred = pred + model.predict(features.iloc[test])
            folds.append((r2_score(y[test], pred), np.sqrt(np.mean((y[test] - pred) ** 2)),
                          mean_absolute_error(y[test], pred)))
        last[name] = (test, pred)
        r2, rmse, mae = np.mean(folds, axis=0)
        rows.append({"Model": name, "R²": r2, "RMSE": rmse, "MAE": mae,
                     "Folds with lower RMSE than persistence": folds})
    base = [f[1] for f in rows[0]["Folds with lower RMSE than persistence"]]
    for row in rows:
        own = [f[1] for f in row["Folds with lower RMSE than persistence"]]
        row["Folds with lower RMSE than persistence"] = sum(a < b for a, b in zip(own, base))
    table = pd.DataFrame(rows)
    table.to_csv("results/08_next_day_forecast.csv", index=False)
    print(f"{len(X)} forecast days\n{table.round(3).to_string(index=False)}")

    test, pred = last["Extra Trees + tomorrow's weather"]
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(dates[test], y[test], color="#8a8f98", lw=1.2, label="Recorded AQI")
    ax.plot(dates[test], pred, color="#1f6f8b", lw=1.2, label="Forecast")
    ax.set_ylabel("AQI")
    ax.set_title("Next-day forecast on the final test fold (Extra Trees + weather)", loc="left", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig("figures/08_next_day_forecast.png", dpi=160)


if __name__ == "__main__":
    main()
