"""A calendar that suggests the best time to go out in Patna, then grades itself.

Each run:
1. Updates the forecast for coming days. A day's forecast is frozen at 5 am that day.
2. Grades past days against the Rajbansi Nagar station, whose readings reach the OpenAQ
   archive about three days later.
3. Rewrites the calendar, so old events say whether the advice was right.

Run daily by .github/workflows/calendar.yml, which keeps the output on the `live` branch.
Usage: python src/calendar_feed.py OUTPUT_DIR
"""
import gzip
import io
import json
import sys
from pathlib import Path

import pandas as pd
import requests

from aqi import category, particulate_aqi
from live import DAY_END, DAY_START, WINDOW, best_window, load_cities, outlook

CITY = "Patna"
STATION = 10599
ARCHIVE = "https://openaq-data-archive.s3.amazonaws.com/records/csv.gz/locationid={id}/year={d:%Y}/month={d:%m}/location-{id}-{d:%Y%m%d}.csv.gz"
USUAL_START = 13  # baseline: always going out from 1 pm to 4 pm
GIVE_UP_DAYS = 14


def clock(hour):
    return f"{hour % 12 or 12} {'AM' if hour < 12 else 'PM'}"


def station_hours(day):
    """Hourly recorded PM2.5 and PM10 for a day, or None if not published yet."""
    response = requests.get(ARCHIVE.format(id=STATION, d=day), timeout=30)
    if response.status_code in (403, 404):
        return None
    response.raise_for_status()
    df = pd.read_csv(io.BytesIO(gzip.decompress(response.content)))
    df = df[df["parameter"].isin(["pm25", "pm10"]) & df["value"].between(0, 1000, inclusive="neither")]
    # Readings are stamped at the end of each 15 minutes
    df["time"] = pd.to_datetime(df["datetime"].str[:19]) - pd.Timedelta(seconds=1)
    df = df[df["time"].dt.normalize() == day]
    return df.pivot_table(index=df["time"].dt.hour, columns="parameter", values="value").reindex(columns=["pm25", "pm10"])


def update_forecasts(log, now):
    daily, hourly = outlook(load_cities()[CITY])
    for day, row in daily.iterrows():
        if now >= day + pd.Timedelta(hours=DAY_START):
            continue  # the day has started, so its forecast is frozen
        best = best_window(hourly, day)
        log[f"{day:%Y-%m-%d}"] = {
            "issued": f"{now:%Y-%m-%d %H:%M}", "start": best["start"].hour, "comfortable": best["comfortable"],
            "aqi": round(row["aqi"]), "low": round(row["low"]), "high": round(row["high"]), "alert": bool(row["alert"])}


def grade(entry, hours):
    """Compare the suggested hours with the day's average, and the AQI with the forecast range."""
    daytime = hours["pm25"].reindex(range(DAY_START, DAY_END))

    def cleaner(start):
        window = daytime.loc[start:start + WINDOW - 1]
        return None if window.isna().any() else round(100 * (1 - window.mean() / daytime.mean()), 1)

    result = {"cleaner": cleaner(entry["start"]), "usual": cleaner(USUAL_START)}
    if daytime.count() < 12 or result["cleaner"] is None or result["usual"] is None:
        return {"missing": True}
    if (hours.count() >= 18).all():
        means = hours.mean()
        result["aqi"] = round(float(particulate_aqi(means[["pm25"]], means[["pm10"]])[0]))
    return result


def grade_past(log, now):
    for key, entry in log.items():
        day = pd.Timestamp(key)
        age = (now.normalize() - day).days
        if age < 1 or "result" in entry:
            continue
        hours = station_hours(day)
        if hours is not None:
            entry["result"] = grade(entry, hours)
        elif age > GIVE_UP_DAYS:
            entry["result"] = {"missing": True}


def score(log):
    results = [(e, e["result"]) for e in log.values() if "result" in e and "missing" not in e["result"]]
    with_aqi = [(e, r) for e, r in results if "aqi" in r]
    return {"days": len(results),
            "right": sum(r["cleaner"] > 0 for _, r in results),
            "usual_right": sum(r["usual"] > 0 for _, r in results),
            "aqi_days": len(with_aqi),
            "aqi_in_range": sum(e["low"] <= r["aqi"] <= e["high"] for e, r in with_aqi)}


def score_text(s):
    if not s["days"]:
        return "No days graded yet. Station readings arrive about 3 days later."
    return (f"Score so far: right on {s['right']} of {s['days']} days. "
            f"Always going out 1 to 4 PM: {s['usual_right']} of {s['days']}.")


def verdict(entry):
    result = entry.get("result")
    if result is None:
        return None
    if "missing" in result:
        return "➖ Not graded: station data missing"
    if result["cleaner"] > 0:
        return f"✅ Right: air was {result['cleaner']:.0f}% cleaner than the day's average"
    return f"❌ Wrong: air was {-result['cleaner']:.0f}% dirtier than the day's average"


def event_text(entry):
    estimate = f"AQI about {entry['aqi']} ({category(entry['aqi'])}), likely {entry['low']} to {entry['high']}."
    done = verdict(entry)
    if done:
        actual = entry["result"].get("aqi")
        return done, estimate + (f" Recorded: {actual}." if actual is not None else "")
    if entry["alert"]:
        return (f"😷 Cleanest hours · bad air risk, AQI ~{entry['aqi']}",
                estimate + " Keep it short and wear an N95.")
    if not entry["comfortable"]:
        return f"🌦️ Cleanest hours, but hot or rainy · AQI ~{entry['aqi']}", estimate
    return f"🌤️ Best time to go out · AQI ~{entry['aqi']}", estimate


def fold(line):
    """iCalendar lines may hold at most 75 bytes; longer ones continue after a space."""
    out, size = "", 0
    for char in line:
        width = len(char.encode())
        if size + width > 74:
            out, size = out + "\r\n ", 1
        out, size = out + char, size + width
    return out


def escape(text):
    return text.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\n", "\\n")


def to_ics(log, now):
    stamp = (now - pd.Timedelta(hours=5, minutes=30)).strftime("%Y%m%dT%H%M%SZ")
    total = score_text(score(log))
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//Bahar Jaayein//Patna//EN", "METHOD:PUBLISH",
             f"X-WR-CALNAME:Bahar Jaayein? {CITY}", "X-WR-TIMEZONE:Asia/Kolkata",
             "REFRESH-INTERVAL;VALUE=DURATION:PT6H", "X-PUBLISHED-TTL:PT6H"]
    for key, entry in sorted(log.items()):
        start = pd.Timestamp(key) + pd.Timedelta(hours=entry["start"]) - pd.Timedelta(hours=5, minutes=30)
        title, detail = event_text(entry)
        lines += ["BEGIN:VEVENT", f"UID:{key}-{CITY.lower()}@bahar-jaayein", f"DTSTAMP:{stamp}", f"LAST-MODIFIED:{stamp}",
                  f"DTSTART:{start:%Y%m%dT%H%M%SZ}", f"DTEND:{start + pd.Timedelta(hours=WINDOW):%Y%m%dT%H%M%SZ}",
                  f"SUMMARY:{escape(title)}",
                  "DESCRIPTION:" + escape(f"{detail}\n\n{total}\n\nAn estimate, not an official reading or medical advice. "
                                          "Data: Open-Meteo (CC BY 4.0), CAMS, OpenAQ."),
                  "TRANSP:TRANSPARENT"]
        if "result" not in entry:
            lines += ["BEGIN:VALARM", "ACTION:DISPLAY", "TRIGGER:-PT30M", f"DESCRIPTION:{escape(title)}", "END:VALARM"]
        lines.append("END:VEVENT")
    return "\r\n".join(map(fold, lines + ["END:VCALENDAR"])) + "\r\n"


def to_scoreboard(log):
    s = score(log)
    lines = [f"# Bahar Jaayein? scoreboard: {CITY}", "",
             "Written automatically every day. Each forecast is frozen at 5 am, then graded against the Rajbansi Nagar "
             "station about three days later. \"Right\" means the suggested 3 hours had less PM2.5 than the 5 am to 9 pm average.",
             "", f"**{score_text(s)}**", ""]
    if s["aqi_days"]:
        lines += [f"Recorded AQI fell inside the forecast range on {s['aqi_in_range']} of {s['aqi_days']} days.", ""]
    lines += ["| Day | Suggested | Forecast AQI | Recorded AQI | Verdict |", "|---|---|---|---|---|"]
    for key, e in sorted(log.items(), reverse=True):
        actual = e.get("result", {}).get("aqi", "")
        lines.append(f"| {key} | {clock(e['start'])} to {clock(e['start'] + WINDOW)} | {e['aqi']} ({e['low']} to {e['high']}) "
                     f"| {actual} | {verdict(e) or '⏳ Waiting'} |")
    return "\n".join(lines) + "\n"


def main():
    out = Path(sys.argv[1])
    path = out / "log.json"
    log = json.loads(path.read_text()) if path.exists() else {}
    now = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)
    update_forecasts(log, now)
    grade_past(log, now)
    path.write_text(json.dumps(dict(sorted(log.items())), indent=1) + "\n")
    (out / "patna.ics").write_text(to_ics(log, now), newline="")
    (out / "README.md").write_text(to_scoreboard(log))
    print(to_scoreboard(log))


if __name__ == "__main__":
    main()
