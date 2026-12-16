"""Send one morning push notification with the day's air outlook, using ntfy.sh.

Run daily by .github/workflows/daily-notify.yml. Set NTFY_TOPIC to a private, hard to guess
topic name; without it the message is only printed.
"""
import os

import pandas as pd
import requests

from aqi import category
from live import best_window, load_cities, outlook


def hour(time):
    return f"{time:%I %p}".lstrip("0")


def build_message(name, city, now):
    daily, hourly = outlook(city, days=2)
    row = daily.iloc[0]
    title = f"{name} air today: about {row['aqi']:.0f}, {category(row['aqi'])}"
    lines = [f"Likely {row['low']:.0f} to {row['high']:.0f}."]
    if row["alert"]:
        title = f"Bad air risk in {name} today"
        lines = [f"Estimate {row['aqi']:.0f}, could reach {row['high']:.0f}. "
                 "Wear an N95 outside and skip hard outdoor exercise."]
    best = best_window(hourly, daily.index[0], after=now)
    if best:
        when = f"{hour(best['start'])} to {hour(best['start'] + pd.Timedelta(hours=3))}"
        if not best["comfortable"]:
            lines.append(f"No cool, dry window left today. Cleanest air: {when}.")
        elif best["cleaner"] < 10:
            lines.append("Air is similar all day, so go whenever suits you.")
        else:
            lines.append(f"Best time out: {when}, when the air should be cleanest.")
    return title, " ".join(lines)


def main():
    name = os.environ.get("CITY") or "Patna"
    now = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)
    title, body = build_message(name, load_cities()[name], now)
    print(title, body, sep="\n")
    topic = os.environ.get("NTFY_TOPIC")
    if not topic:
        print("NTFY_TOPIC is not set, so nothing was sent.")
        return
    requests.post("https://ntfy.sh", json={"topic": topic, "title": title, "message": body},
                  timeout=20).raise_for_status()
    print("Sent.")


if __name__ == "__main__":
    main()
