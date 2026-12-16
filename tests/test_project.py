"""Checks on the AQI scale, the forecasting features and the Streamlit app."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import live  # noqa: E402
from aqi import category, particulate_aqi  # noqa: E402


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("value, expected", [
    (50, "Good"), (51, "Satisfactory"), (150, "Moderate"), (250, "Poor"),
    (350, "Very Poor"), (450, "Severe"), (900, "Severe")])
def test_category(value, expected):
    assert category(value) == expected


def test_particulate_aqi_uses_the_worse_pollutant():
    assert particulate_aqi(30, 100) == 100
    assert particulate_aqi(90, 50) == 200


def test_categories_match_the_dataset():
    df = pd.read_csv(ROOT / "data/processed/air_quality_cleaned.csv")
    assert (df["AQI"].map(category) == df["AQI Category"]).all()


def test_forecast_features_do_not_see_the_future():
    forecast = load("08_next_day_forecast")
    n = 60
    df = pd.DataFrame({"Date": pd.date_range("2020-01-01", periods=n),
                       "PM10 (ug/m3)": np.arange(n, dtype=float),
                       "AQI": np.arange(n, dtype=float)})
    before = forecast.build_features(df)
    df.loc[40:, ["AQI", "PM10 (ug/m3)"]] = 9999.0
    pd.testing.assert_frame_equal(before.iloc[:40], forecast.build_features(df).iloc[:40])


def fake_get_json(url, **params):
    """Two days of offline data: cleaner air from 06:00 to 08:59."""
    if url == live.AIR_URL:
        times = pd.date_range("2026-01-01", periods=48, freq="h")
        pm = [10.0 if t.hour in (6, 7, 8) else 40.0 for t in times]
        return {"hourly": {"time": times.astype(str).tolist(), "pm2_5": pm, "pm10": pm}}
    return {"daily": {"time": ["2026-01-01", "2026-01-02"], **{w: [20.0, 20.0] for w in live.WEATHER}}}


def test_live_outlook(monkeypatch):
    monkeypatch.setattr(live, "get_json", fake_get_json)
    daily, hourly = live.outlook()
    assert len(daily) == 2 and daily["aqi"].between(0, 500).all()
    assert (daily["low"] <= daily["aqi"]).all() and (daily["aqi"] <= daily["high"]).all()
    assert live.cleanest_window(hourly, "2026-01-02").hour == 6


def open_app():
    return AppTest.from_file(str(ROOT / "streamlit_aqi_app.py"), default_timeout=120).run()


def test_app_survives_live_data_outage(monkeypatch):
    def fail(url, **params):
        raise ConnectionError
    streamlit.cache_data.clear()
    monkeypatch.setattr(live, "get_json", fail)
    app = open_app()
    assert not app.exception and app.warning


def test_app_pages_and_prediction(monkeypatch):
    streamlit.cache_data.clear()
    monkeypatch.setattr(live, "get_json", fake_get_json)
    app = open_app()
    assert not app.exception and len(app.metric) == 2
    app.sidebar.radio[0].set_value("🎯 Predict").run()
    start = app.metric[0].value
    app.slider[0].set_value(app.slider[0].max).run()
    assert app.metric[0].value != start
    for page in app.sidebar.radio[0].options:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, page
