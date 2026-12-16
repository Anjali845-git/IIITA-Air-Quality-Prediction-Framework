"""Calibrate the live CAMS feed against recorded Hyderabad AQI (August 2022 to October 2023).

Scores come from TimeSeriesSplit, so each test period is later than its training period.
Run with --download to refresh the saved Open-Meteo data.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit

from aqi import category, particulate_aqi
from live import (AIR_URL, CALIBRATION, FEATURES, WEATHER, daily_air, daily_frame, get_json,
                  hourly_frame)

AIR_CSV = "data/external/open_meteo_air_daily.csv"
WEATHER_CSV = "data/external/open_meteo_weather_daily.csv"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


def download():
    air = get_json(AIR_URL, hourly="pm2_5,pm10", start_date="2022-08-01", end_date="2023-10-27")
    daily_air(hourly_frame(air))[["pm2_5", "pm10"]].round(3).to_csv(AIR_CSV)
    weather = get_json(ARCHIVE_URL, daily=",".join(WEATHER), start_date="2016-08-01", end_date="2023-10-28")
    daily_frame(weather).to_csv(WEATHER_CSV)


def main():
    if "--download" in sys.argv:
        download()
    df = pd.read_csv(AIR_CSV, index_col="time", parse_dates=True)
    df["raw_aqi"] = particulate_aqi(df["pm2_5"], df["pm10"])
    df["log_pm25"] = np.log1p(df["pm2_5"])
    df = df.join(pd.read_csv(WEATHER_CSV, index_col="time", parse_dates=True))
    recorded = pd.read_excel("data/raw/hyderabad_air_quality.xlsx").set_index("Date")["AQI"]
    recorded = pd.to_numeric(recorded, errors="coerce")
    df["recorded"] = recorded
    # Seasonal guess: average of +/- 7 calendar days in the years before the live archive begins
    past = recorded[recorded.index < df.index.min()].dropna()
    by_day = past.groupby(past.index.dayofyear).mean().reindex(range(1, 367))
    wrapped = pd.concat([by_day, by_day, by_day], ignore_index=True)
    smooth = wrapped.rolling(15, center=True, min_periods=1).mean().iloc[366:732].to_numpy()
    df["seasonal"] = smooth[df.index.dayofyear - 1]
    df = df.dropna()

    parts = []
    for train, test in TimeSeriesSplit(n_splits=4).split(df):
        model = LinearRegression().fit(df.iloc[train][FEATURES], df.iloc[train]["recorded"])
        part = df.iloc[test][["recorded", "raw_aqi", "seasonal"]].copy()
        part["calibrated"] = model.predict(df.iloc[test][FEATURES])
        parts.append(part)
    tested = pd.concat(parts)
    rows = []
    for name, col in [("Live feed, uncorrected", "raw_aqi"), ("Seasonal average of earlier years", "seasonal"),
                      ("Live feed, calibrated", "calibrated")]:
        error = tested["recorded"] - tested[col]
        rows.append({"Method": name, "MAE": error.abs().mean(), "RMSE": (error ** 2).mean() ** 0.5,
                     "Correct category (%)": 100 * (tested[col].map(category) == tested["recorded"].map(category)).mean()})
    table = pd.DataFrame(rows)
    table.to_csv("results/09_live_calibration.csv", index=False)
    print(f"{len(df)} overlapping days, {len(tested)} tested\n{table.round(2).to_string(index=False)}")

    model = LinearRegression().fit(df[FEATURES], df["recorded"])
    CALIBRATION.write_text(json.dumps({
        "intercept": model.intercept_,
        "coefficients": dict(zip(FEATURES, model.coef_)),
        "error_80": float((tested["recorded"] - tested["calibrated"]).abs().quantile(0.8)),
        "fitted_on": f"{df.index.min():%Y-%m-%d} to {df.index.max():%Y-%m-%d}",
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
