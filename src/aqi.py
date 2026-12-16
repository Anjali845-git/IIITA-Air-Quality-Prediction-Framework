"""India's National AQI scale (CPCB): categories and particulate sub-indices."""
import numpy as np

AQI_LEVELS = [0, 50, 100, 200, 300, 400, 500]
CATEGORIES = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]

# 24-hour concentration breakpoints (μg/m³) matching AQI_LEVELS.
# "Severe" is open-ended, so its upper breakpoints are an approximation.
PM25_BREAKPOINTS = [0, 30, 60, 90, 120, 250, 380]
PM10_BREAKPOINTS = [0, 50, 100, 250, 350, 430, 510]


def category(aqi):
    """Return the CPCB category for an AQI value."""
    for upper, name in zip(AQI_LEVELS[1:], CATEGORIES):
        if aqi <= upper:
            return name
    return CATEGORIES[-1]


def particulate_aqi(pm25, pm10):
    """AQI implied by PM2.5 and PM10 alone: the larger of the two sub-indices."""
    return np.maximum(np.interp(pm25, PM25_BREAKPOINTS, AQI_LEVELS),
                      np.interp(pm10, PM10_BREAKPOINTS, AQI_LEVELS))
