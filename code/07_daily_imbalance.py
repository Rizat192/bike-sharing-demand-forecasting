"""Decision-focused model: predict the daily peak deficit D and peak surplus S of
every station directly (one row per station-day, daily.py) instead of deriving
them from hourly forecasts. Median model for the stock decision, 10% and 90%
quantile models for an interval, corrected by conformal offsets estimated on the
out-of-sample forecasts of the previous 61 days.
Rolling-origin evaluation over 2025, same protocol as 05_train.py.
Feature set and objective were chosen on 2024 in dev_daily.py (results/daily_dev.csv)."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from config import DATA, RES, cached, cached_json
from daily import build
from stock import label, midpoint, peaks, simulate

QS = [0.1, 0.5, 0.9]
PARAMS = dict(objective="quantile", learning_rate=0.05, num_leaves=31, min_child_samples=50,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=-1)

d, G, ctx = build()
FEATS = G["base"] + G["shape"]
print("station-days:", len(d), "features:", len(FEATS), flush=True)


def forecast(tr, te, n_trees):
    """Quantile forecasts of D and S for the rows of te."""
    o = te[["station_id", "date", "D", "S", "D_lag7", "S_lag7", "D_mean4w", "S_mean4w"]].copy()
    for t in "DS":
        q = np.column_stack([lgb.LGBMRegressor(n_estimators=n_trees[t], alpha=a, **PARAMS)
                             .fit(tr[FEATS], tr[t]).predict(te[FEATS]) for a in QS])
        q = np.sort(np.maximum(q, 0), axis=1)  # no negative values, no quantile crossing
        for a, col in zip(QS, q.T):
            o[f"{t}_q{a}"] = col
    return o


# number of trees: early stopping of the median model on Nov-Dec 2024
tr, va = d[d.date < "2024-11-01"], d[(d.date >= "2024-11-01") & (d.date < "2025-01-01")]


def stop_early():
    return {t: lgb.LGBMRegressor(n_estimators=4000, alpha=0.5, **PARAMS).fit(
        tr[FEATS], tr[t], eval_set=[(va[FEATS], va[t])], eval_metric="l1",
        callbacks=[lgb.early_stopping(100, verbose=False)]).best_iteration_ for t in "DS"}


n_trees = cached_json("n_trees_daily", stop_early)
print("trees:", n_trees, flush=True)

# rolling-origin forecasts; Nov-Dec 2024 only seeds the conformal calibration
past, out = cached("folds_daily", "seed", lambda: forecast(tr, va, n_trees)), []
for start in pd.date_range("2025-01-01", "2025-12-01", freq="MS"):
    o = cached("folds_daily", f"{start:%Y-%m}", lambda: forecast(
        d[d.date < start], d[(d.date >= start) & (d.date < start + pd.offsets.MonthBegin(1))], n_trees))
    cal = past[past.date >= start - pd.Timedelta(days=61)]
    for t in "DS":  # shift each bound so that it would have had the nominal coverage recently
        o[f"{t}_lo"] = np.maximum(0, o[f"{t}_q0.1"] + (cal[t] - cal[f"{t}_q0.1"]).quantile(0.1))
        o[f"{t}_hi"] = o[f"{t}_q0.9"] + (cal[t] - cal[f"{t}_q0.9"]).quantile(0.9)
    out.append(o)
    past = pd.concat([past, o])
    print(f"{start:%Y-%m} done", flush=True)
pred = pd.concat(out)
pred["station_id"] = pred.station_id.astype(str)
pred = pred.sort_values(["station_id", "date"])
pred.to_parquet(DATA / "predictions_daily.parquet", index=False)

# ---- evaluation on 2025 ---------------------------------------------------------
c, n25 = ctx["c"], (ctx["days"] >= pd.Timestamp("2025-01-01")).sum()
sq = (len(ctx["stations"]), n25)
dep, arr = ctx["dep"][:, -n25:], ctx["arr"][:, -n25:]
D, S = peaks(arr - dep)
col = lambda name: pred[name].to_numpy().reshape(sq)
assert np.allclose(col("D"), D)

hp = pd.read_parquet(DATA / "predictions.parquet", columns=["station_id", "hour", "departures_lgbm", "arrivals_lgbm"])
hp["station_id"] = hp.station_id.astype(str)
hp = hp.sort_values(["station_id", "hour"])
hourly = peaks((hp.arrivals_lgbm - hp.departures_lgbm).to_numpy().reshape(sq + (24,)))

points = {"same weekday last week": (col("D_lag7"), col("S_lag7")),
          "mean of 4 same weekdays": (col("D_mean4w"), col("S_mean4w")),
          "hourly LightGBM, derived": hourly,
          "direct LightGBM, median": (col("D_q0.5"), col("S_q0.5"))}
y, trips = label(D, S, c).ravel(), dep.sum() + arr.sum()
rows, sim = [], []


def add_sim(name, s0):
    lost, blocked = simulate(s0, dep, arr, c)
    sim.append(dict(strategy=name, unserved_departures=lost, blocked_arrivals=blocked,
                    failed_share=(lost + blocked) / trips))


add_sim("half capacity", np.broadcast_to(0.5 * c, D.shape))
for name, (Dp, Sp) in points.items():
    f1 = f1_score(y, label(Dp, Sp, c).ravel(), labels=[1, 2], average=None)
    rows.append(dict(model=name, MAE_deficit=np.abs(D - Dp).mean(), MAE_surplus=np.abs(S - Sp).mean(),
                     F1_deficit=f1[0], F1_surplus=f1[1]))
    add_sim(f"{name}: midpoint", midpoint(Dp, Sp, c))
add_sim("perfect forecast: midpoint", midpoint(D, S, c))
add_sim("optimal stock (hindsight)", d.stock[d.date >= "2025-01-01"].to_numpy().reshape(sq))

cover = []
for t, v in (("D", D), ("S", S)):
    for kind, lo, hi in (("raw quantiles", f"{t}_q0.1", f"{t}_q0.9"), ("conformal", f"{t}_lo", f"{t}_hi")):
        cover.append(dict(target=t, interval=kind, coverage=((v >= col(lo)) & (v <= col(hi))).mean(),
                          below=(v < col(lo)).mean(), above=(v > col(hi)).mean(),
                          mean_width=(col(hi) - col(lo)).mean()))

pd.DataFrame(rows).to_csv(RES / "daily_metrics.csv", index=False)
pd.DataFrame(sim).to_csv(RES / "simulation_daily.csv", index=False)
pd.DataFrame(cover).to_csv(RES / "daily_intervals.csv", index=False)
for table in (rows, sim, cover):
    print(pd.DataFrame(table).round(4).to_string(index=False))
