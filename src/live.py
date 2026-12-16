"""Live AQI outlook for Hyderabad from Open-Meteo, corrected with the project's recorded data.

The CAMS model behind the live feed reads far below recorded particulate levels in
Hyderabad, so its output is calibrated (see 09_live_calibration.py) before it is shown.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from aqi import particulate_aqi

PLACE = {"latitude": 17.385, "longitude": 78.4867, "timezone": "Asia/Kolkata"}
AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
WEATHER = ["temperature_2m_mean", "relative_humidity_2m_mean", "wind_speed_10m_mean", "precipitation_sum"]
FEATURES = ["log_pm25"] + WEATHER
CALIBRATION = Path(__file__).resolve().parents[1] / "models" / "live_calibration.json"

ADVICE = {  # based on CPCB's health statements for each category
    "Good": "Minimal impact. A good day to be outdoors.",
    "Satisfactory": "Minor breathing discomfort is possible for sensitive people.",
    "Moderate": "People with asthma, lung or heart disease, children and older adults may feel "
                "discomfort. Keep long outdoor exercise to the cleaner hours.",
    "Poor": "Breathing discomfort is likely with prolonged exposure. Limit time outdoors.",
    "Very Poor": "Prolonged exposure can cause respiratory illness. Avoid outdoor exercise.",
    "Severe": "Affects healthy people too. Stay indoors where possible.",
}


def get_json(url, **params):
    response = requests.get(url, params={**PLACE, **params}, timeout=20)
    response.raise_for_status()
    return response.json()


def hourly_frame(payload):
    df = pd.DataFrame(payload["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    return df.set_index("time")


def daily_frame(payload):
    df = pd.DataFrame(payload["daily"])
    df["time"] = pd.to_datetime(df["time"])
    return df.set_index("time")


def daily_air(hourly):
    """Daily means, keeping only days with at least 18 hours of data."""
    groups = hourly[["pm2_5", "pm10"]].resample("D")
    daily = groups.mean()[(groups.count() >= 18).all(axis=1)]
    daily["raw_aqi"] = particulate_aqi(daily["pm2_5"], daily["pm10"])
    daily["log_pm25"] = np.log1p(daily["pm2_5"])
    return daily


def load_calibration():
    return json.loads(CALIBRATION.read_text())


def calibrate(daily, calibration):
    """Apply the linear correction and attach the typical error range."""
    out = daily.dropna(subset=FEATURES).copy()
    weights = calibration["coefficients"]
    out["aqi"] = (calibration["intercept"] + sum(out[f] * weights[f] for f in FEATURES)).clip(0, 500)
    out["low"] = (out["aqi"] - calibration["error_80"]).clip(lower=0)
    out["high"] = (out["aqi"] + calibration["error_80"]).clip(upper=500)
    return out


def cleanest_window(hourly, day, start=5, end=21, length=3):
    """First hour of the waking-hours window with the lowest modelled PM2.5."""
    day = pd.Timestamp(day)
    values = hourly.loc[day + pd.Timedelta(hours=start):day + pd.Timedelta(hours=end - 1), "pm2_5"]
    means = values.rolling(length).mean().dropna()
    return None if means.empty else means.idxmin() - pd.Timedelta(hours=length - 1)


def outlook(days=3):
    """Return (daily calibrated outlook starting today, hourly modelled PM2.5)."""
    hourly = hourly_frame(get_json(AIR_URL, hourly="pm2_5,pm10", forecast_days=days))
    weather = daily_frame(get_json(WEATHER_URL, daily=",".join(WEATHER), forecast_days=days))
    return calibrate(daily_air(hourly).join(weather), load_calibration()), hourly
