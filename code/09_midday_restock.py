"""Two restocking moments per day instead of one: 00:00 and 13:00.
The day is split into a morning window (00-13) and an afternoon window (13-24);
for each window the peak deficit D and peak surplus S are predicted and the stock
is set to the middle of the feasible range, as in 07_daily_imbalance.py.
The afternoon forecast is made twice: with the information of 00:00 only, and at
13:00 with the trips of the morning already observed.
Rolling-origin evaluation over 2025; the restocking hour was fixed in advance."""
import lightgbm as lgb
import numpy as np
import pandas as pd

from config import DATA, RES, cached, cached_json
from daily import build
from stock import midpoint, optimal_stock, peaks, simulate

SPLIT = 13
PARAMS = dict(objective="quantile", alpha=0.5, learning_rate=0.05, num_leaves=31, min_child_samples=50,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=-1)

d, G, ctx = build()
stations, days, c = ctx["stations"], ctx["days"], ctx["c"]
dep = {"am": ctx["dep"][:, :, :SPLIT], "pm": ctx["dep"][:, :, SPLIT:]}
arr = {"am": ctx["arr"][:, :, :SPLIT], "pm": ctx["arr"][:, :, SPLIT:]}

# window targets and their lags, aligned with the station-day table
seg = pd.DataFrame({"station_id": np.repeat(stations, len(days)), "date": np.tile(days, len(stations))})
for w in ("am", "pm"):
    seg[f"D_{w}"], seg[f"S_{w}"] = (x.ravel() for x in peaks(arr[w] - dep[w]))
seg["dep_morning"], seg["arr_morning"] = dep["am"].sum(axis=2).ravel(), arr["am"].sum(axis=2).ravel()
g = seg.groupby("station_id", sort=False)
lags = {"am": [], "pm": []}
for col in ["D_am", "S_am", "D_pm", "S_pm", "dep_morning", "arr_morning"]:
    seg[f"{col}_lag1"], seg[f"{col}_lag7"] = g[col].shift(1), g[col].shift(7)
    seg[f"{col}_mean4w"] = np.mean([g[col].shift(k) for k in (7, 14, 21, 28)], axis=0)
    if col[0] in "DS":
        lags[col[-2:]] += [f"{col}_lag1", f"{col}_lag7", f"{col}_mean4w"]
# known at 13:00: what the morning looked like and how it compares with a usual morning
for x in ("dep", "arr"):
    seg[f"{x}_morning_ratio"] = (seg[f"{x}_morning"] + 1) / (seg[f"{x}_morning_mean4w"] + 1)
MORNING = ["dep_morning", "arr_morning", "dep_morning_ratio", "arr_morning_ratio", "D_am", "S_am"]
d = d.astype({"station_id": str}).merge(seg, on=["station_id", "date"]).astype({"station_id": "category"})

base = G["base"] + G["shape"]
MODELS = {  # name: (targets window, features)
    "am_model": ("am", base + lags["am"]),
    "pm_midnight": ("pm", base + lags["pm"]),
    "pm_1300": ("pm", base + lags["pm"] + MORNING),
}

# number of trees: early stopping on Nov-Dec 2024
tr, va = d[d.date < "2024-11-01"], d[(d.date >= "2024-11-01") & (d.date < "2025-01-01")]


def stop_early():
    return {f"{name} {t}": lgb.LGBMRegressor(n_estimators=4000, **PARAMS).fit(
        tr[feats], tr[t], eval_set=[(va[feats], va[t])], eval_metric="l1",
        callbacks=[lgb.early_stopping(100, verbose=False)]).best_iteration_
        for name, (w, feats) in MODELS.items() for t in (f"D_{w}", f"S_{w}")}


n_trees = cached_json("n_trees_midday", stop_early)
print("trees:", n_trees, flush=True)


def forecast(start):
    tr, te = d[d.date < start], d[(d.date >= start) & (d.date < start + pd.offsets.MonthBegin(1))]
    o = te[["station_id", "date"] + [f"{t}_{w}{s}" for t in "DS" for w in ("am", "pm") for s in ("", "_mean4w")]].copy()
    for name, (w, feats) in MODELS.items():
        for t in (f"D_{w}", f"S_{w}"):
            m = lgb.LGBMRegressor(n_estimators=n_trees[f"{name} {t}"], **PARAMS).fit(tr[feats], tr[t])
            o[f"{t[0]}_{name}"] = np.maximum(m.predict(te[feats]), 0)
    return o


out = []
for start in pd.date_range("2025-01-01", "2025-12-01", freq="MS"):
    out.append(cached("folds_midday", f"{start:%Y-%m}", lambda: forecast(start)))
    print(f"{start:%Y-%m} done", flush=True)
pred = pd.concat(out).astype({"station_id": str}).sort_values(["station_id", "date"])
pred.to_parquet(DATA / "predictions_midday.parquet", index=False)

# ---- evaluation on 2025 ---------------------------------------------------------
n25 = (days >= pd.Timestamp("2025-01-01")).sum()
sq = (len(stations), n25)
dep = {w: a[:, -n25:] for w, a in dep.items()}
arr = {w: a[:, -n25:] for w, a in arr.items()}
col = lambda name: pred[name].to_numpy().reshape(sq)
assert np.allclose(col("D_am"), peaks(arr["am"] - dep["am"])[0])
trips = sum(a.sum() for a in dep.values()) + sum(a.sum() for a in arr.values())
half = np.broadcast_to(0.5 * c, sq)
rows = []


def add(name, s_am, s_pm):
    fails = sum(sum(simulate(s, dep[w], arr[w], c)) for w, s in (("am", s_am), ("pm", s_pm)))
    rows.append(dict(strategy=name, failed_share=fails / trips))


stock = lambda suffix_am, suffix_pm: (midpoint(col(f"D_{suffix_am}"), col(f"S_{suffix_am}"), c),
                                      midpoint(col(f"D_{suffix_pm}"), col(f"S_{suffix_pm}"), c))
add("half capacity at 00:00 and 13:00", half, half)
add("mean of 4 same weekdays", *stock("am_mean4w", "pm_mean4w"))
add("LightGBM, afternoon forecast made at 00:00", *stock("am_model", "pm_midnight"))
add("LightGBM, afternoon forecast made at 13:00", *stock("am_model", "pm_1300"))
add("perfect forecast", midpoint(col("D_am"), col("S_am"), c), midpoint(col("D_pm"), col("S_pm"), c))
add("optimal stock (hindsight)", optimal_stock(dep["am"], arr["am"], c), optimal_stock(dep["pm"], arr["pm"], c))

mae = {name: {t: np.abs(col(f"{t}_{w}") - col(f"{t}_{name}")).mean() for t in "DS"} for name, (w, _) in MODELS.items()}
print("MAE of window peaks:", {k: {t: round(x, 2) for t, x in v.items()} for k, v in mae.items()})
pd.DataFrame(rows).to_csv(RES / "midday.csv", index=False)
print(pd.DataFrame(rows).round(4).to_string(index=False))
