"""Shared paths, feature groups and model settings."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

TARGETS = ["departures", "arrivals"]
N_STATIONS = 200


def both(*suffixes):
    return [f"{t}_{s}" for t in TARGETS for s in suffixes]


# every demand feature is known at 00:00 of the forecast day (day-ahead setting)
GROUPS = {
    "calendar": ["hod", "dow", "month", "holiday", "workday"],
    "lags": both("lag24", "lag48", "lag168", "mean7d", "mean4w", "day"),
    "weather": ["temperature_2m", "relative_humidity_2m", "precipitation", "snowfall", "wind_speed_10m"],
    # extensions tested in dev_ablation.py
    "lags_ext": both("lag336", "std4w", "week", "trend"),
    "daily": both("prev_day", "prev7_days", "same_dow_day"),
    "city": ["city_lag24", "city_lag168", "city_prev_day"],
    "weather_ext": ["precip_day", "temp_max_day", "precip_3h",
                    "temperature_lag24", "precipitation_lag24", "temperature_lag168",
                    "precipitation_lag168", "temperature_mean4w", "precipitation_mean4w"],
    "calendar_ext": ["holiday_adjacent"],
}
BASE = ["station_id"] + GROUPS["calendar"] + GROUPS["lags"] + GROUPS["weather"]
EXTRA = ["lags_ext", "daily", "city", "weather_ext", "calendar_ext"]
ALL = BASE + [f for g in EXTRA for f in GROUPS[g]]


def cached(folder, name, make):
    """Parquet cache for one piece (e.g. one month) of a long run."""
    path = DATA / folder / f"{name}.parquet"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        make().to_parquet(path, index=False)
    return pd.read_parquet(path)


LGB = dict(objective="poisson", learning_rate=0.1, num_leaves=63, min_child_samples=100,
           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=-1)

# feature set of the final model: the extension with the largest validation gain
# (results/ablation.csv); adding the other groups on top did not help (results/tuning.csv,
# where SELECTED with default settings is worse than BASE + daily)
FEATURES = BASE + GROUPS["daily"]
SELECTED = BASE + GROUPS["daily"] + GROUPS["weather_ext"] + GROUPS["calendar_ext"]  # used by dev_tune.py


def cached_json(name, make):
    """JSON cache in results/ for settings found by early stopping."""
    path = RES / f"{name}.json"
    if not path.exists():
        path.write_text(json.dumps(make()))
    return json.loads(path.read_text())
