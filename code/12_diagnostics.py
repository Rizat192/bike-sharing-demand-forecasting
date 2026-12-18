"""Numbers that describe the data and support the interpretation of the 2025 results:
0. size and composition of the data set;
1. how close the hourly model is to the error of pure Poisson noise;
2. which part of the failed trips no start-of-day stock could avoid, and where it sits;
3. confidence intervals for the differences between strategies and models
   (block bootstrap over weeks, 2000 resamples)."""
import numpy as np
import pandas as pd
from scipy.stats import poisson

from config import DATA, RES
from stock import failed, label, load_capacity, midpoint, optimal_stock, peaks

rng = np.random.default_rng(0)
facts = {}

# ---- the data set ---------------------------------------------------------------------
files = sorted(p for p in (DATA / "hourly").glob("2*.parquet") if "stations" not in p.name)
monthly = pd.concat([pd.read_parquet(p, columns=["station_id", "departures"]).groupby("station_id").departures.sum()
                     for p in files], axis=1)
g = pd.read_parquet(DATA / "grid.parquet")
facts["data: trips in the archives"] = monthly.sum().sum()
facts["data: stations in the archives"] = len(monthly)
facts["data: stations active in every month"] = ((monthly > 0).sum(axis=1) == len(files)).sum()
facts["data: departures at the selected stations"] = g.departures.sum()
facts["data: their share of all departures"] = g.departures.sum() / monthly.sum().sum()
facts["data: station-hours"] = len(g)
facts["data: mean departures per station-hour"] = g.departures.mean()
facts["data: share of station-hours without departures"] = (g.departures == 0).mean()
facts["data: share of departures by members"] = g.departures_member.sum() / g.departures.sum()
facts["data: share of departures on electric bikes"] = g.departures_electric.sum() / g.departures.sum()
cap = pd.read_parquet(DATA / "stations.parquet").capacity
facts["data: stations with a known capacity"] = (cap > 0).sum()
facts["data: median capacity"] = cap[cap > 0].median()
wf = pd.read_parquet(DATA / "weather.parquet").set_index("hour")
wo = pd.read_parquet(DATA / "weather_observed.parquet").set_index("hour")
in25 = wf.index >= "2025-01-01"
facts["data: mean absolute error of the temperature forecast, 2025"] = (wf - wo).temperature_2m[in25].abs().mean()
del monthly, g, wf, wo

# ---- hourly model against the noise floor -----------------------------------------
h = pd.read_parquet(DATA / "predictions.parquet")
h["station_id"] = h.station_id.astype(str)
h = h.sort_values(["station_id", "hour"])
stations, days = h.station_id.unique(), h.hour.dt.normalize().unique()
shape = (len(stations), len(days), 24)
cube = lambda col: h[col].to_numpy(float).reshape(shape)
dep, arr = cube("departures"), cube("arrivals")
lam = np.clip(cube("departures_lgbm"), 1e-6, None)
facts["hourly MAE, LightGBM"] = np.abs(dep - lam).mean()
facts["hourly MAE if errors were pure Poisson noise"] = (2 * lam * poisson.pmf(np.floor(lam), lam)).mean()
facts["hourly MAE, 4-week mean"] = np.abs(dep - cube("departures_mean4w")).mean()
facts["dispersion: mean squared error / forecast"] = ((dep - lam) ** 2 / lam).mean()
facts["WAPE of daily station totals, LightGBM"] = (np.abs(dep.sum(2) - lam.sum(2)).sum() / dep.sum())

# ---- failed trips per station-day under each start-of-day stock ---------------------
c = load_capacity(stations)
q = pd.read_parquet(DATA / "predictions_daily.parquet").sort_values(["station_id", "date"])
sq = shape[:2]
col = lambda name: q[name].to_numpy().reshape(sq)
D, S = peaks(arr - dep)
stock = {"half capacity": np.broadcast_to(0.5 * c, sq),
         "mean of 4 same weekdays": midpoint(col("D_mean4w"), col("S_mean4w"), c),
         "hourly LightGBM": midpoint(*peaks(cube("arrivals_lgbm") - cube("departures_lgbm")), c),
         "daily LightGBM": midpoint(col("D_q0.5"), col("S_q0.5"), c),
         "optimal (hindsight)": optimal_stock(dep, arr, c)}
fail = {k: failed(v, dep, arr, c) for k, v in stock.items()}
trips = dep.sum(2) + arr.sum(2)
model, best = fail["daily LightGBM"], fail["optimal (hindsight)"]
facts["failed share, daily LightGBM"] = model.sum() / trips.sum()
facts["share of its failed trips that no stock could avoid"] = best.sum() / model.sum()
by_station = np.sort(best.sum(1))[::-1]
facts["share of unavoidable failed trips at the 20 worst stations"] = by_station[:20].sum() / best.sum()
facts["mean peak deficit per station-day"], facts["mean peak surplus per station-day"] = D.mean(), S.mean()
risk = label(D, S, c)
facts["share of station-days with a deficit risk"] = (risk == 1).mean()
facts["share of station-days with a surplus risk"] = (risk == 2).mean()
over = (D > c) | (S > c)
facts["share of station-days where D or S exceeds capacity"] = over.mean()
facts["share of the model's failed trips on those station-days"] = model[over].sum() / model.sum()
dow = pd.DatetimeIndex(days).dayofweek
for i, name in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]):
    m = dow == i
    facts[f"avoidable failed trips per 1000 trips, {name}"] = 1000 * (model - best)[:, m].sum() / trips[:, m].sum()
pd.Series(facts, name="value").rename_axis("quantity").to_csv(RES / "diagnostics.csv")
print(pd.Series(facts).round(4).to_string())

# ---- block bootstrap over weeks -------------------------------------------------------
weeks = np.arange(len(days)) // 7
n_weeks = weeks.max() + 1


def by_week(x):
    """Sum a per-day series within weeks."""
    return np.bincount(weeks, weights=x, minlength=n_weeks)


def interval(num_a, num_b, den):
    """Point value and 95% interval of (sum a - sum b) / sum den, resampling weeks."""
    pick = rng.integers(0, n_weeks, size=(2000, n_weeks))
    a, b, d = by_week(num_a), by_week(num_b), by_week(den)
    stat = (a[pick].sum(1) - b[pick].sum(1)) / d[pick].sum(1)
    return (num_a.sum() - num_b.sum()) / den.sum(), *np.quantile(stat, [0.025, 0.975])


zero, day_trips = np.zeros(len(days)), trips.sum(0)
rows = []
for name, f in fail.items():
    rows.append(("failed share: " + name, *interval(f.sum(0), zero, day_trips)))
for a, b in (("hourly LightGBM", "daily LightGBM"), ("mean of 4 same weekdays", "daily LightGBM"),
             ("mean of 4 same weekdays", "hourly LightGBM"), ("half capacity", "daily LightGBM")):
    rows.append((f"failed share: {a} minus {b}", *interval(fail[a].sum(0), fail[b].sum(0), day_trips)))
hours = np.full(len(days), shape[0] * 24.0)
err = {m: np.abs(dep - cube(f"departures_{m}")).sum((0, 2)) for m in ("mean4w", "ridge", "lgbm")}
for a, b in (("ridge", "lgbm"), ("mean4w", "lgbm")):
    rows.append((f"hourly MAE: {a} minus {b}", *interval(err[a], err[b], hours)))
boot = pd.DataFrame(rows, columns=["quantity", "value", "ci_low", "ci_high"])
boot.to_csv(RES / "bootstrap.csv", index=False)
print(boot.round(5).to_string(index=False))
