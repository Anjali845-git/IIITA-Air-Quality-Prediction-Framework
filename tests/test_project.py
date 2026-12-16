"""Checks on the AQI scale, the forecasting features and the Streamlit app."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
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


def test_app_pages_and_prediction():
    app = AppTest.from_file(str(ROOT / "streamlit_aqi_app.py"), default_timeout=120).run()
    assert not app.exception
    start = app.metric[0].value
    app.slider[0].set_value(app.slider[0].max).run()
    assert app.metric[0].value != start
    for page in app.sidebar.radio[0].options:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, page
