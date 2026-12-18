"""Hourly weather for New York as it was forecast one day ahead (Open-Meteo
Previous Runs API), so the models only see what was known when the demand
forecast was issued. That archive starts on 2024-01-19; earlier hours, which are
used only by lag features, are filled with observed values (ERA5 archive)."""
import pandas as pd
import requests

from config import DATA

VARS = ["temperature_2m", "relative_humidity_2m", "precipitation", "snowfall", "wind_speed_10m"]
WHERE = {"latitude": 40.75, "longitude": -73.98, "start_date": "2024-01-01",
         "end_date": "2025-12-31", "timezone": "America/New_York"}


def fetch(url, variables):
    r = requests.get(url, timeout=120, params=WHERE | {"hourly": ",".join(variables)})
    r.raise_for_status()
    w = pd.DataFrame(r.json()["hourly"]).rename(columns={"time": "hour"})
    w["hour"] = pd.to_datetime(w["hour"])
    return w.set_index("hour")


forecast = fetch("https://previous-runs-api.open-meteo.com/v1/forecast", [f"{v}_previous_day1" for v in VARS])
forecast.columns = VARS
observed = fetch("https://archive-api.open-meteo.com/v1/archive", VARS)
observed.reset_index().to_parquet(DATA / "weather_observed.parquet", index=False)
missing = forecast.isna().any(axis=1)
print(f"hours without an archived forecast: {missing.sum()}, last one {forecast.index[missing].max()}")
w = forecast.fillna(observed)
w.reset_index().to_parquet(DATA / "weather.parquet", index=False)

print(w.shape, w.index.min(), w.index.max(), "missing:", int(w.isna().sum().sum()))
err = (forecast - observed)[~missing]
print("forecast minus observed, mean absolute difference:")
print(err.abs().mean().round(2).to_string())
