"""Turn the day-ahead hourly forecasts of 2025 into start-of-day stock decisions
and measure their quality: error of peak deficit/surplus, detection of critical
station-days, and a simulation of the observed trips (see stock.py)."""
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from config import DATA, RES
from stock import label, load_capacity, midpoint, peaks, simulate

MODELS = ["naive168", "mean4w", "histmean", "ridge", "lgbm"]

p = pd.read_parquet(DATA / "predictions.parquet")
p["station_id"] = p.station_id.astype(str)
p = p.sort_values(["station_id", "hour"])
stations, days = p.station_id.unique(), p.hour.dt.normalize().unique()
shape = (len(stations), len(days), 24)
assert len(p) == np.prod(shape)
c = load_capacity(stations)
cube = lambda col: p[col].to_numpy(dtype="float64").reshape(shape)

dep, arr = cube("departures"), cube("arrivals")
D, S = peaks(arr - dep)
y = label(D, S, c)
print("station-days:", y.size, "deficit risk:", (y == 1).mean().round(3), "surplus risk:", (y == 2).mean().round(3))

trips = dep.sum() + arr.sum()
rows, sim = [], []


def add_sim(name, s0):
    lost, blocked = simulate(s0, dep, arr, c)
    sim.append(dict(strategy=name, unserved_departures=lost, blocked_arrivals=blocked,
                    failed_share=(lost + blocked) / trips))


add_sim("half capacity", np.broadcast_to(0.5 * c, D.shape))
for m in MODELS:
    Dp, Sp = peaks(cube(f"arrivals_{m}") - cube(f"departures_{m}"))
    pr, rc, f1, _ = precision_recall_fscore_support(y.ravel(), label(Dp, Sp, c).ravel(),
                                                    labels=[1, 2], zero_division=0)
    rows.append(dict(model=m, MAE_deficit=np.abs(D - Dp).mean(), MAE_surplus=np.abs(S - Sp).mean(),
                     precision_deficit=pr[0], recall_deficit=rc[0], F1_deficit=f1[0],
                     precision_surplus=pr[1], recall_surplus=rc[1], F1_surplus=f1[1]))
    add_sim(f"forecast: {m}", midpoint(Dp, Sp, c))
add_sim("perfect forecast", midpoint(D, S, c))

pd.DataFrame(rows).to_csv(RES / "imbalance_metrics.csv", index=False)
pd.DataFrame(sim).to_csv(RES / "simulation.csv", index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False))
print(pd.DataFrame(sim).round(4).to_string(index=False))

# example of the operator's priority list for one weekday
i = list(days).index(pd.Timestamp("2025-09-17"))
names = pd.read_parquet(DATA / "stations.parquet").name
ex = pd.DataFrame({"station": names.reindex(stations).values, "capacity": c[:, 0],
                   "pred_deficit": Dp[:, i], "pred_surplus": Sp[:, i],
                   "actual_deficit": D[:, i], "actual_surplus": S[:, i],
                   "recommended_stock": midpoint(Dp, Sp, c)[:, i]})
ex["pressure"] = (ex.pred_surplus - ex.pred_deficit) / ex.capacity
ex.sort_values("pressure").round(1).to_csv(RES / "priority_2025-09-17.csv", index=False)
