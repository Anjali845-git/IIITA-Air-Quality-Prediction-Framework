"""Live air outlook from Open-Meteo, corrected per city with recorded station data.

The CAMS model behind the feed is biased differently in each city: far too low in
Hyderabad, far too high in Patna. Corrections come from 09_live_calibration.py and are
shared with the web page through docs/calibration.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from aqi import particulate_aqi

AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
WEATHER = ["temperature_2m_mean", "relative_humidity_2m_mean", "wind_speed_10m_mean", "precipitation_sum"]
CALIBRATION = Path(__file__).resolve().parents[1] / "docs" / "calibration.json"

ALERT_RAW_AQI = 200  # uncorrected feed value that triggers the bad-air alert
MAX_FEELS_LIKE = 37  # °C; hotter hours are not suggested
MAX_RAIN_CHANCE = 50  # %
DAY_START, DAY_END, WINDOW = 5, 21, 3

ADVICE = {  # based on CPCB's health statements for each category
    "Good": "Minimal impact. A good day to be outdoors.",
    "Satisfactory": "Fine for most people. Sensitive people may feel minor breathing discomfort.",
    "Moderate": "People with asthma, lung or heart disease, children and older adults may feel "
                "discomfort. Keep long outdoor exercise to the cleaner hours.",
    "Poor": "Breathing discomfort is likely with prolonged exposure. Limit time outdoors.",
    "Very Poor": "Prolonged exposure can cause respiratory illness. Avoid outdoor exercise.",
    "Severe": "Affects healthy people too. Stay indoors where possible.",
}


def load_cities():
    return json.loads(CALIBRATION.read_text())


def get_json(url, city, **params):
    place = {"latitude": city["latitude"], "longitude": city["longitude"], "timezone": "Asia/Kolkata"}
    response = requests.get(url, params={**place, **params}, timeout=20)
    response.raise_for_status()
    return response.json()


def frame(block):
    df = pd.DataFrame(block)
    df["time"] = pd.to_datetime(df["time"])
    return df.set_index("time")


def daily_air(hourly):
    """Daily means, keeping only days with at least 18 hours of data."""
    groups = hourly[["pm2_5", "pm10"]].resample("D")
    return add_air_features(groups.mean()[(groups.count() >= 18).all(axis=1)])


def add_air_features(daily):
    daily = daily.copy()
    daily["raw_aqi"] = particulate_aqi(daily["pm2_5"], daily["pm10"])
    daily["log_pm25"] = np.log1p(daily["pm2_5"])
    return daily


def calibrate(daily, city):
    """Apply the city's correction, an 80% range, and a bad-air alert.

    The correction smooths out extremes and underestimates the worst days, so a very high
    uncorrected feed raises an alert and uses the wider errors seen on such days.
    """
    weights = city["coefficients"]
    out = daily.dropna(subset=list(weights)).copy()
    out["aqi"] = (city["intercept"] + sum(out[f] * w for f, w in weights.items())).clip(0, 500)
    out["alert"] = out["raw_aqi"] >= ALERT_RAW_AQI
    for i, name in enumerate(["low", "high"]):
        shift = out["alert"].map({True: city["range_alert"][i], False: city["range_normal"][i]})
        out[name] = (out["aqi"] + shift).clip(0, 500)
    return out


def best_window(hourly, day, after=None):
    """Cleanest 3-hour window between 5 am and 9 pm, avoiding extreme heat and likely rain.

    Returns start time, whether the heat and rain limits could be met, and how much cleaner the
    feed says it is (%). The feed exaggerates that gap, so it is only used to spot flat days. Returns None if fewer than 3 hours are left.
    """
    day = pd.Timestamp(day)
    hours = hourly.loc[day + pd.Timedelta(hours=DAY_START):day + pd.Timedelta(hours=DAY_END - 1)]
    average = hours["pm2_5"].mean()
    if after is not None:
        hours = hours[hours.index >= pd.Timestamp(after).ceil("h")]
    level = hours["pm2_5"].rolling(WINDOW).mean()
    pleasant = ((hours["apparent_temperature"] <= MAX_FEELS_LIKE)
                & (hours["precipitation_probability"].fillna(0) < MAX_RAIN_CHANCE))
    ok = pleasant.astype(int).rolling(WINDOW).sum() == WINDOW
    level = level.dropna()
    if level.empty:
        return None
    comfortable = bool(ok.any())
    end = (level[ok.reindex(level.index)] if comfortable else level).idxmin()
    return {"start": end - pd.Timedelta(hours=WINDOW - 1), "comfortable": comfortable,
            "cleaner": float(100 * (1 - level[end] / average))}


def outlook(city, days=3):
    """Return (daily corrected outlook starting today, hourly feed with weather)."""
    air = frame(get_json(AIR_URL, city, hourly="pm2_5,pm10", forecast_days=days)["hourly"])
    weather = get_json(WEATHER_URL, city, daily=",".join(WEATHER),
                       hourly="apparent_temperature,precipitation_probability", forecast_days=days)
    hourly = air.join(frame(weather["hourly"]))
    return calibrate(daily_air(air).join(frame(weather["daily"])), city), hourly
