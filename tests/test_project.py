"""Checks on the AQI scale, the forecasting features and the Streamlit app."""
import importlib.util
import json
import shutil
import subprocess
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


AIR_TIMES = pd.date_range("2026-01-01", periods=48, freq="h")


def fake_get_json(url, city, **params):
    """Two offline days: cleanest at 06:00-08:59, but 06:00-11:59 is too hot on day two."""
    times = AIR_TIMES.strftime("%Y-%m-%dT%H:%M").tolist()
    if url == live.AIR_URL:
        pm = [10.0 if t.hour in (6, 7, 8) else 20.0 if t.hour in (15, 16, 17) else 40.0 for t in AIR_TIMES]
        return {"hourly": {"time": times, "pm2_5": pm, "pm10": [2 * x for x in pm]}}
    feels = [42.0 if t.day == 2 and 6 <= t.hour < 12 else 25.0 for t in AIR_TIMES]
    return {"hourly": {"time": times, "apparent_temperature": feels, "precipitation_probability": [0] * 48},
            "daily": {"time": ["2026-01-01", "2026-01-02"], **{w: [20.0, 22.0] for w in live.WEATHER}}}


def test_live_outlook(monkeypatch):
    monkeypatch.setattr(live, "get_json", fake_get_json)
    for city in live.load_cities().values():
        daily, hourly = live.outlook(city)
        assert len(daily) == 2 and daily["aqi"].between(0, 500).all()
        assert (daily["low"] <= daily["aqi"]).all() and (daily["aqi"] <= daily["high"]).all()
    assert live.best_window(hourly, "2026-01-01")["start"].hour == 6
    assert live.best_window(hourly, "2026-01-02")["start"].hour == 15  # avoids the heat
    assert live.best_window(hourly, "2026-01-01", after="2026-01-01 09:10")["start"].hour == 15
    assert live.best_window(hourly, "2026-01-01", after="2026-01-01 19:00") is None


def test_very_high_feed_raises_alert():
    city = live.load_cities()["Patna"]
    days = pd.DataFrame({"pm2_5": [20.0, 150.0], "pm10": [40.0, 200.0], **{w: 20.0 for w in live.WEATHER}})
    out = live.calibrate(live.add_air_features(days), city)
    assert out["alert"].tolist() == [False, True]
    assert out["high"].iloc[1] > 200


def test_error_ranges_surround_estimate():
    for city in live.load_cities().values():
        for low, high in (city["range_normal"], city["range_alert"]):
            assert low < 0 < high


def test_calendar_freezes_forecasts(monkeypatch):
    feed = load("calendar_feed")
    monkeypatch.setattr(live, "get_json", fake_get_json)
    log = {}
    feed.update_forecasts(log, pd.Timestamp("2026-01-01 06:00"))  # day one has already started
    assert list(log) == ["2026-01-02"] and log["2026-01-02"]["start"] == 15


def test_calendar_grades_itself(monkeypatch):
    feed = load("calendar_feed")
    hours = pd.DataFrame({"pm25": 40.0, "pm10": 80.0}, index=range(24))
    hours.loc[15:17, "pm25"] = 20.0
    hours.loc[6:8, "pm25"] = 60.0
    monkeypatch.setattr(feed, "station_hours", lambda day: hours if day.day < 4 else None)
    entry = {"aqi": 70, "low": 50, "high": 95, "alert": False, "comfortable": True}
    log = {"2026-01-02": {**entry, "start": 15}, "2026-01-03": {**entry, "start": 6}, "2026-01-04": {**entry, "start": 15}}
    feed.grade_past(log, pd.Timestamp("2026-01-05 04:00"))
    assert feed.verdict(log["2026-01-02"]).startswith("✅")
    assert feed.verdict(log["2026-01-03"]).startswith("❌")
    assert "result" not in log["2026-01-04"]
    assert feed.score(log) == {"days": 2, "right": 1, "usual_right": 2, "aqi_days": 2, "aqi_in_range": 2}

    ics = feed.to_ics(log, pd.Timestamp("2026-01-05 04:00"))
    assert all(len(line.encode()) <= 75 for line in ics.split("\r\n"))
    assert ics.count("BEGIN:VEVENT") == 3 and "DTSTART:20260102T093000Z" in ics  # 3 pm in India


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js is not installed")
def test_web_page_matches_python(monkeypatch):
    monkeypatch.setattr(live, "get_json", fake_get_json)
    for city in live.load_cities().values():
        daily, hourly = live.outlook(city)
        data = json.dumps([fake_get_json(live.AIR_URL, city), fake_get_json(live.WEATHER_URL, city), city])
        script = ("const O=require(process.argv[1]);const [a,w,c]=JSON.parse(process.argv[2]);"
                  "console.log(JSON.stringify(O.outlook(a,w,c).map(d=>[d.aqi,d.low,d.high,O.bestWindow(d).start])))")
        web = json.loads(subprocess.check_output(["node", "-e", script, str(ROOT / "docs/outlook.js"), data]))
        python = [[r["aqi"], r["low"], r["high"], live.best_window(hourly, d)["start"].hour] for d, r in daily.iterrows()]
        np.testing.assert_allclose(web, python)


def open_app():
    return AppTest.from_file(str(ROOT / "streamlit_aqi_app.py"), default_timeout=120).run()


def test_app_survives_live_data_outage(monkeypatch):
    def fail(url, city, **params):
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
