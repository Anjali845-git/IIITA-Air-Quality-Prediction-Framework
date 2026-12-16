"""Correct the live feed for each city and check the "best time to go out" advice.

Scores use TimeSeriesSplit, so every tested day is later than its training days.
Patna readings: Rajbansi Nagar station (BSPCB/CPCB), from the OpenAQ archive.
"""
import json

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit

from aqi import category, particulate_aqi
from live import ALERT_RAW_AQI, CALIBRATION, DAY_END, DAY_START, WEATHER, WINDOW, add_air_features

CITIES = {
    "Patna": {"latitude": 25.5995, "longitude": 85.1137, "features": ["raw_aqi"] + WEATHER, "splits": 5},
    "Hyderabad": {"latitude": 17.385, "longitude": 78.4867, "features": ["log_pm25"] + WEATHER, "splits": 4},
}


def read(path):
    return pd.read_csv(path, index_col="time", parse_dates=True)


def hyderabad_days():
    df = add_air_features(read("data/external/open_meteo_air_daily.csv"))
    df = df.join(read("data/external/open_meteo_weather_daily.csv"))
    recorded = pd.read_excel("data/raw/hyderabad_air_quality.xlsx").set_index("Date")["AQI"]
    recorded = pd.to_numeric(recorded, errors="coerce")
    df["recorded"] = recorded
    # Baseline: average of +/- 7 calendar days in the years before the live archive begins
    past = recorded[recorded.index < df.index.min()].dropna()
    by_day = past.groupby(past.index.dayofyear).mean().reindex(range(1, 367))
    wrapped = pd.concat([by_day, by_day, by_day], ignore_index=True)
    smooth = wrapped.rolling(15, center=True, min_periods=1).mean().iloc[366:732].to_numpy()
    df["seasonal"] = smooth[df.index.dayofyear - 1]
    return df.dropna()


def patna_days(hourly):
    groups = hourly.resample("D")
    mean, count = groups.mean(), groups.count()
    df = add_air_features(mean[["pm2_5", "pm10"]])
    for source, target in zip(["temperature_2m", "relative_humidity_2m", "wind_speed_10m"], WEATHER):
        df[target] = mean[source]
    df["precipitation_sum"] = groups["precipitation"].sum()
    enough = (count[["station_pm25", "station_pm10"]] >= 18).all(axis=1)
    df["recorded"] = pd.Series(particulate_aqi(mean["station_pm25"], mean["station_pm10"]), mean.index).where(enough)
    return df.dropna()


def apply(city, df):
    return (city["intercept"] + sum(df[f] * w for f, w in city["coefficients"].items())).clip(0, 500)


def fit(df, features):
    model = LinearRegression().fit(df[features], df["recorded"])
    return {"intercept": model.intercept_, "coefficients": dict(zip(features, model.coef_))}


def evaluate(df, features, splits, other):
    parts = []
    for train, test in TimeSeriesSplit(n_splits=splits).split(df):
        part = df.iloc[test][["recorded"]].copy()
        part["Uncorrected feed"] = df.iloc[test]["raw_aqi"]
        if "seasonal" in df:
            part["Seasonal average of earlier years"] = df.iloc[test]["seasonal"]
        part["Other city's correction"] = apply(other, df.iloc[test])
        part["Own correction"] = apply(fit(df.iloc[train], features), df.iloc[test])
        parts.append(part)
    return pd.concat(parts)


def check_best_time(hourly):
    """Did the feed's cleanest 3 hours really have cleaner recorded air than the day's average?"""
    rows = []
    for day, hours in hourly.groupby(hourly.index.normalize()):
        hours = hours[(hours.index.hour >= DAY_START) & (hours.index.hour < DAY_END)]
        if len(hours) < DAY_END - DAY_START or hours[["station_pm25", "pm2_5"]].isna().any().any():
            continue
        real = hours["station_pm25"].rolling(WINDOW).mean()
        rows.append({"month": day.month, "average": hours["station_pm25"].mean(),
                     "suggested": real[hours["pm2_5"].rolling(WINDOW).mean().idxmin()], "worst": real.max()})
    df = pd.DataFrame(rows)
    table = []
    for label, part in [("All year", df), ("Winter (Nov to Feb)", df[df["month"].isin([11, 12, 1, 2])])]:
        table.append({"Period": label, "Days": len(part), "Day average PM2.5": part["average"].mean(),
                      "Suggested 3 hours": part["suggested"].mean(), "Worst 3 hours": part["worst"].mean(),
                      "Days it was cleaner than average (%)": 100 * (part["suggested"] < part["average"]).mean()})
    return pd.DataFrame(table)


def main():
    hourly = read("data/external/patna_hourly.csv")
    days = {"Patna": patna_days(hourly), "Hyderabad": hyderabad_days()}
    full = {name: fit(days[name], spec["features"]) for name, spec in CITIES.items()}
    rows, output = [], {}
    for name, spec in CITIES.items():
        other = full["Hyderabad" if name == "Patna" else "Patna"]
        tested = evaluate(days[name], spec["features"], spec["splits"], other)
        for method in tested.columns[1:]:
            error = tested["recorded"] - tested[method]
            same = tested["recorded"].map(category) == tested[method].map(category)
            rows.append({"City": name, "Method": method, "Days tested": len(tested), "MAE": error.abs().mean(),
                         "RMSE": (error ** 2).mean() ** 0.5, "Correct category (%)": 100 * same.mean()})
        error = tested["recorded"] - tested["Own correction"]
        alert, poor = tested["Uncorrected feed"] >= ALERT_RAW_AQI, tested["recorded"] > 200
        enough = alert.sum() >= 30  # too few alert days give a meaningless range
        normal_range = error[~alert].quantile([0.1, 0.9]).tolist()
        if alert.any():
            print(f"{name}: {poor.sum()} Poor or worse days, underestimated by {error[poor].mean():.0f} on average. "
                  f"Alert raised on {alert.sum()} days, catching {(alert & poor).sum()} of them.")
        output[name] = {"latitude": spec["latitude"], "longitude": spec["longitude"], **full[name],
                        "range_normal": normal_range,
                        "range_alert": error[alert].quantile([0.1, 0.9]).tolist() if enough else normal_range,
                        "poor_days_if_alert_percent": round(100 * poor[alert].mean()) if enough else None,
                        "fitted_on": f"{days[name].index.min():%b %Y} to {days[name].index.max():%b %Y}"}
    table = pd.DataFrame(rows)
    table.to_csv("results/09_live_calibration.csv", index=False)
    times = check_best_time(hourly)
    times.to_csv("results/09_best_time_check.csv", index=False)
    print(table.round(1).to_string(index=False), "\n", times.round(1).to_string(index=False))
    year = times.iloc[0]
    gain = 100 * (1 - year["Suggested 3 hours"] / year["Day average PM2.5"])
    output["Patna"]["best_time_check"] = (
        f"Checked on {year['Days']} days at a Patna station, the suggested hours averaged {gain:.0f}% less PM2.5 "
        f"than the day's average and were cleaner on {year.iloc[-1]:.0f}% of days.")
    CALIBRATION.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
