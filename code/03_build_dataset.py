"""Build the modelling panel: complete station x hour grid for the busiest
stations with weather, calendar and lagged-demand features.
The forecast for a whole day is issued at 00:00, so every demand feature of
hour t uses data from t-24 or earlier."""
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from config import ALL, DATA, N_STATIONS, TARGETS

files = sorted(p for p in (DATA / "hourly").glob("2*.parquet") if "stations" not in p.name)
months = [p.stem for p in files]
print("months:", months[0], "-", months[-1], len(months))

# stations active in every month, ranked by total departures (one month in memory at a time)
monthly = pd.concat([pd.read_parquet(p).groupby("station_id").departures.sum() for p in files], axis=1)
active, totals = (monthly > 0).sum(axis=1), monthly.sum(axis=1)
top = totals[active == len(months)].nlargest(N_STATIONS).index
print(f"stations in all months: {(active == len(months)).sum()}, kept: {len(top)}, "
      f"share of departures: {totals[top].sum() / totals.sum():.1%}")

hourly = pd.concat(pd.read_parquet(p)[lambda d: d.station_id.isin(top)] for p in files)
hours = pd.date_range(f"{months[0]}01", pd.Timestamp(f"{months[-1]}01") + pd.offsets.MonthBegin(1),
                      freq="h", inclusive="left")  # also drops trips ending in the next month
grid = pd.MultiIndex.from_product([top, hours], names=["station_id", "hour"])
panel = hourly.groupby(["station_id", "hour"]).sum().reindex(grid, fill_value=0).reset_index()
del hourly
panel.to_parquet(DATA / "grid.parquet", index=False)  # raw hourly counts, reused by 07 and the figures
panel = panel[["station_id", "hour"] + TARGETS]

# calendar
h = panel.hour
panel["hod"], panel["dow"], panel["month"] = h.dt.hour, h.dt.dayofweek, h.dt.month
holidays = USFederalHolidayCalendar().holidays(hours.min(), hours.max())
date = h.dt.normalize()
panel["holiday"] = date.isin(holidays).astype("int8")
panel["workday"] = ((panel.dow < 5) & (panel.holiday == 0)).astype("int8")
panel["holiday_adjacent"] = (date.isin(holidays + pd.Timedelta(days=1))
                             | date.isin(holidays - pd.Timedelta(days=1))).astype("int8")

# lagged demand per station (rows are sorted by station, hour on a complete grid)
f32 = lambda s: s.astype("float32")
for col in TARGETS:
    g = panel.groupby("station_id", sort=False)[col]
    lags = {k: f32(g.shift(k)) for k in range(24, 673, 24)}
    for k in (24, 48, 168, 336):
        panel[f"{col}_lag{k}"] = lags[k]
    weekly = [lags[k] for k in range(168, 673, 168)]
    panel[f"{col}_mean7d"] = np.mean([lags[k] for k in range(24, 169, 24)], axis=0)
    panel[f"{col}_mean4w"] = np.mean(weekly, axis=0)
    panel[f"{col}_std4w"] = np.std(weekly, axis=0)
    del lags, weekly
    # average hourly level over the last known 24 h / 7 days / 4 weeks
    roll = lambda n: f32(g.transform(lambda s: s.shift(24).rolling(n).mean()))
    panel[f"{col}_day"], panel[f"{col}_week"] = roll(24), roll(168)
    panel[f"{col}_trend"] = (panel[f"{col}_week"] + 1) / (roll(672) + 1)
    # calendar-day totals: yesterday, mean of the last 7 days, same weekday last week
    total = f32(panel.groupby(["station_id", date], sort=False)[col].transform("sum"))
    gt = total.groupby(panel.station_id, sort=False)
    panel[f"{col}_prev_day"] = gt.shift(24)
    panel[f"{col}_prev7_days"] = np.mean([gt.shift(24 * k) for k in range(1, 8)], axis=0)
    panel[f"{col}_same_dow_day"] = gt.shift(168)

# system-wide departures of the selected stations
city = panel.groupby("hour").departures.sum()
city_day = city.groupby(city.index.normalize()).transform("sum")
city = pd.DataFrame({"city_lag24": city.shift(24), "city_lag168": city.shift(168),
                     "city_prev_day": city_day.shift(24)})
panel = panel.join(city, on="hour")

# weather of the forecast hour, of its day, and of the hours the demand lags refer to
w = pd.read_parquet(DATA / "weather.parquet").set_index("hour")
day = w.index.normalize()
w["precip_day"] = w.precipitation.groupby(day).transform("sum")
w["temp_max_day"] = w.temperature_2m.groupby(day).transform("max")
w["precip_3h"] = w.precipitation.rolling(3, min_periods=1).sum()
for v in ("temperature", "precipitation"):
    src = w["temperature_2m"] if v == "temperature" else w[v]
    w[f"{v}_lag24"], w[f"{v}_lag168"] = src.shift(24), src.shift(168)
    w[f"{v}_mean4w"] = np.mean([src.shift(k) for k in range(168, 673, 168)], axis=0)
panel = panel.join(w, on="hour")

panel = panel.dropna(subset=ALL[1:])  # first 4 weeks have no complete lags
panel["station_id"] = panel.station_id.astype("category")
float_cols = panel.select_dtypes("float64").columns
panel[float_cols] = panel[float_cols].astype("float32")
panel = panel.sort_values(["hour", "station_id"], ignore_index=True)

panel.to_parquet(DATA / "panel.parquet", index=False)
stations = pd.concat(pd.read_parquet(p) for p in (DATA / "hourly").glob("2*_stations.parquet"))
stations = stations[stations.station_id.isin(top)].sort_values("trips").groupby("station_id").last()
stations[["name", "lat", "lng"]].to_parquet(DATA / "stations.parquet")

print(panel.shape, panel.hour.min(), panel.hour.max())
print("missing values:", int(panel.isna().sum().sum()), "features:", len(ALL))
print(panel[TARGETS].describe().T)
