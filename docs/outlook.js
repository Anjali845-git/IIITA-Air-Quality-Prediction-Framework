// Browser version of src/live.py. tests/test_project.py checks that both give the same results.
(function (root) {
  const LEVELS = [0, 50, 100, 200, 300, 400, 500];
  const NAMES = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"];
  const PM25 = [0, 30, 60, 90, 120, 250, 380], PM10 = [0, 50, 100, 250, 350, 430, 510];
  const ALERT = 200, MAX_FEELS = 37, MAX_RAIN = 50, START = 5, END = 21, WINDOW = 3;

  const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
  const clip = v => Math.min(500, Math.max(0, v));
  const category = v => NAMES[LEVELS.slice(1).findIndex(u => v <= u)] || "Severe";
  function interp(v, xs) {
    if (v >= xs[xs.length - 1]) return 500;
    const i = Math.max(1, xs.findIndex(x => v <= x));
    return LEVELS[i - 1] + (v - xs[i - 1]) * (LEVELS[i] - LEVELS[i - 1]) / (xs[i] - xs[i - 1]);
  }

  // air and weather are raw Open-Meteo responses; city may be null for unchecked places
  function outlook(air, weather, city) {
    const rain = {}, feels = {};
    weather.hourly.time.forEach((t, i) => {
      rain[t] = weather.hourly.precipitation_probability[i] ?? 0;
      feels[t] = weather.hourly.apparent_temperature[i];
    });
    const hours = air.hourly.time.map((t, i) => ({
      day: t.slice(0, 10), hour: +t.slice(11, 13), pm25: air.hourly.pm2_5[i], pm10: air.hourly.pm10[i],
      rain: rain[t], feels: feels[t]
    })).filter(h => h.pm25 != null && h.pm10 != null && h.feels != null);
    const out = [];
    weather.daily.time.forEach((day, i) => {
      const own = hours.filter(h => h.day === day);
      if (own.length < 18) return;
      const pm25 = mean(own.map(h => h.pm25)), pm10 = mean(own.map(h => h.pm10));
      const d = { day, hours: own, raw_aqi: Math.max(interp(pm25, PM25), interp(pm10, PM10)), log_pm25: Math.log1p(pm25) };
      for (const k in weather.daily) if (k !== "time") d[k] = weather.daily[k][i];
      d.alert = d.raw_aqi >= ALERT;
      if (city) {
        d.aqi = clip(city.intercept + Object.entries(city.coefficients).reduce((s, [k, w]) => s + w * d[k], 0));
        const r = d.alert ? city.range_alert : city.range_normal;
        d.low = clip(d.aqi + r[0]); d.high = clip(d.aqi + r[1]);
      }
      out.push(d);
    });
    return out;
  }

  function bestWindow(d, fromHour = START) {
    const day = d.hours.filter(h => h.hour >= START && h.hour < END);
    const average = mean(day.map(h => h.pm25));
    const left = day.filter(h => h.hour >= fromHour);
    const options = [];
    for (let i = 0; i + WINDOW <= left.length; i++) {
      const w = left.slice(i, i + WINDOW);
      options.push({ start: w[0].hour, level: mean(w.map(h => h.pm25)),
                     comfortable: w.every(h => h.feels <= MAX_FEELS && h.rain < MAX_RAIN) });
    }
    if (!options.length) return null;
    const good = options.filter(o => o.comfortable);
    const best = (good.length ? good : options).reduce((a, b) => (b.level < a.level ? b : a));
    return { start: best.start, comfortable: best.comfortable, cleaner: 100 * (1 - best.level / average) };
  }

  function nearest(cities, lat, lon, maxKm = 40) {
    const rad = Math.PI / 180;
    let best = null;
    for (const name in cities) {
      const c = cities[name], x = (lon - c.longitude) * Math.cos(lat * rad), y = lat - c.latitude;
      const km = Math.hypot(x, y) * 111.2;
      if (km <= maxKm && (!best || km < best.km)) best = { name, km };
    }
    return best && best.name;
  }

  const api = { outlook, bestWindow, nearest, category };
  if (typeof module !== "undefined") module.exports = api; else root.Outlook = api;
})(this);
