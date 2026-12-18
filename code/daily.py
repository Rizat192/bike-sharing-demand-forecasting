"""Station-day table for the daily imbalance model (07_daily_imbalance.py, dev_daily.py).
Every feature of day d is known at 00:00 of that day (weather is the day-ahead forecast)."""
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from config import DATA
from stock import load_capacity, optimal_stock, peaks

WINDOWS = {"am": (6, 10), "mid": (10, 16), "pm": (16, 21)}


def build():
    grid = pd.read_parquet(DATA / "grid.parquet")
    grid["station_id"] = grid.station_id.astype(str)
    grid = grid.sort_values(["station_id", "hour"])
    stations, days = grid.station_id.unique(), grid.hour.dt.normalize().unique()
    shape = (len(stations), len(days), 24)
    dep = grid.departures.to_numpy(float).reshape(shape)
    arr = grid.arrivals.to_numpy(float).reshape(shape)
    c = load_capacity(stations)
    D, S = peaks(arr - dep)
    flat = lambda a: a.reshape(-1)

    d = pd.DataFrame({"station_id": np.repeat(stations, len(days)), "date": np.tile(days, len(stations)),
                      "D": flat(D), "S": flat(S), "stock": flat(optimal_stock(dep, arr, c)),
                      "dep": flat(dep.sum(axis=2)), "arr": flat(arr.sum(axis=2)),
                      "capacity": np.repeat(c[:, 0], len(days))})
    d["net_day"] = d.arr - d.dep
    for w, (a, b) in WINDOWS.items():
        d[f"net_{w}"] = flat((arr - dep)[:, :, a:b].sum(axis=2))

    groups = {"base": ["station_id", "capacity"], "shape": [], "typed": [], "robust": [],
              "weather_w": [], "stack": []}
    hol = USFederalHolidayCalendar().holidays(days.min(), days.max())
    d["dow"], d["month"] = d.date.dt.dayofweek, d.date.dt.month
    d["holiday"] = d.date.isin(hol).astype(int)
    d["workday"] = ((d.dow < 5) & (d.holiday == 0)).astype(int)
    d["holiday_adjacent"] = (d.date.isin(hol + pd.Timedelta(days=1))
                             | d.date.isin(hol - pd.Timedelta(days=1))).astype(int)
    groups["base"] += ["dow", "month", "holiday", "workday", "holiday_adjacent"]

    g = d.groupby("station_id", sort=False)
    for col in ["D", "S", "dep", "arr"]:
        lag = {k: g[col].shift(k) for k in range(1, 29)}
        d[f"{col}_lag1"], d[f"{col}_lag7"] = lag[1], lag[7]
        d[f"{col}_mean7"] = np.mean([lag[k] for k in range(1, 8)], axis=0)
        d[f"{col}_mean4w"] = np.mean([lag[k] for k in (7, 14, 21, 28)], axis=0)
        groups["base"] += [f"{col}_lag1", f"{col}_lag7", f"{col}_mean7", f"{col}_mean4w"]
        if col in "DS":
            d[f"{col}_max4w"] = np.max([lag[k] for k in (7, 14, 21, 28)], axis=0)
            d[f"{col}_lag2"], d[f"{col}_lag14"] = lag[2], lag[14]
            groups["base"] += [f"{col}_max4w"]
            groups["shape"] += [f"{col}_lag2", f"{col}_lag14"]
            # less sensitive to one abnormal day (closed station, storm) than the 4-week mean
            d[f"{col}_median4w"] = np.median([lag[k] for k in (7, 14, 21, 28)], axis=0)
            d[f"{col}_mean8w"] = np.nanmean([g[col].shift(k) for k in range(7, 57, 7)], axis=0)
            groups["robust"] += [f"{col}_median4w", f"{col}_mean8w"]
    for col in ["net_day"] + [f"net_{w}" for w in WINDOWS]:  # when in the day the imbalance builds up
        d[f"{col}_lag1"], d[f"{col}_lag7"] = g[col].shift(1), g[col].shift(7)
        d[f"{col}_mean4w"] = np.mean([g[col].shift(k) for k in (7, 14, 21, 28)], axis=0)
        groups["shape"] += [f"{col}_lag1", f"{col}_lag7", f"{col}_mean4w"]
    # the most recent days of the same type: yesterday is a poor guide for a Monday
    gt = d.groupby(["station_id", "workday"], sort=False)
    for col in ["D", "S", "net_day", "net_am", "net_pm"]:
        d[f"{col}_prev_same"] = gt[col].shift(1)
        d[f"{col}_mean5_same"] = gt[col].transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean())
        groups["typed"] += [f"{col}_prev_same", f"{col}_mean5_same"]

    w = pd.read_parquet(DATA / "weather.parquet")
    day, hod = w.hour.dt.normalize(), w.hour.dt.hour
    wd = w.groupby(day).agg(precip_day=("precipitation", "sum"), snow_day=("snowfall", "sum"),
                            temp_max=("temperature_2m", "max"), temp_mean=("temperature_2m", "mean"),
                            wind_mean=("wind_speed_10m", "mean"))
    groups["base"] += list(wd.columns)
    for name in ("am", "pm"):  # commute hours
        a, b = WINDOWS[name]
        part = w[(hod >= a) & (hod < b)].groupby(day)
        wd[f"precip_{name}"], wd[f"temp_{name}"] = part.precipitation.sum(), part.temperature_2m.mean()
    for v in ("precip_day", "temp_max"):  # weather of the day relative to the days the lags come from
        wd[f"{v}_vs_lag7"] = wd[v] - wd[v].shift(7)
        wd[f"{v}_vs_4w"] = wd[v] - np.mean([wd[v].shift(k) for k in (7, 14, 21, 28)], axis=0)
    groups["weather_w"] = [f for f in wd.columns if f not in groups["base"]]
    d = d.join(wd, on="date")

    # stacking: peaks and totals implied by the hourly LightGBM forecasts (NaN before May 2024)
    files = [DATA / "predictions_2024.parquet", DATA / "predictions.parquet"]
    if all(f.exists() for f in files):
        cols = ["station_id", "hour", "departures_lgbm", "arrivals_lgbm"]
        hp = pd.concat(pd.read_parquet(f, columns=cols).astype({"station_id": str}) for f in files)
        hp = hp.sort_values(["station_id", "hour"])
        hdays = hp.hour.dt.normalize().unique()
        hd = hp.departures_lgbm.to_numpy().reshape(len(stations), len(hdays), 24)
        ha = hp.arrivals_lgbm.to_numpy().reshape(len(stations), len(hdays), 24)
        Dh, Sh = peaks(ha - hd)
        st = pd.DataFrame({"station_id": np.repeat(stations, len(hdays)), "date": np.tile(hdays, len(stations)),
                           "D_h": flat(Dh), "S_h": flat(Sh),
                           "dep_h": flat(hd.sum(axis=2)), "arr_h": flat(ha.sum(axis=2))})
        for name, (a, b) in WINDOWS.items():
            st[f"net_{name}_h"] = flat((ha - hd)[:, :, a:b].sum(axis=2))
        groups["stack"] = list(st.columns[2:])
        d = d.merge(st, on=["station_id", "date"], how="left")

    d = d.dropna(subset=groups["base"][1:]).reset_index(drop=True)  # first 4 weeks have no lags
    d["station_id"] = d.station_id.astype("category")
    return d, groups, dict(stations=stations, days=days, dep=dep, arr=arr, c=c)
