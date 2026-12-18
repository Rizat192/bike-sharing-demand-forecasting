"""Day-ahead forecasting of hourly departures and arrivals per station.
Rolling-origin evaluation over 2025: for each month the models are fitted on
all earlier data and predict that month.
Models: seasonal naive (t-168), 4-week same-hour mean, historical mean by
station/weekday/hour, ridge regression, LightGBM (Poisson)."""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
from config import DATA, FEATURES, GROUPS, LGB, RES, TARGETS
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM = GROUPS["lags"] + GROUPS["weather"]  # numeric inputs of the ridge baseline
FEATS = FEATURES

# the panel is sorted by hour, so every training window is a contiguous slice (a view, not a copy)
panel = pd.read_parquet(DATA / "panel.parquet", columns=["hour"] + TARGETS + FEATS)
pa.default_memory_pool().release_unused()
panel["hw"] = panel.hod + 24 * panel.workday  # hour-of-day profile by day type, for ridge
# one float32 matrix for LightGBM; its row slices are views, so folds cost no extra memory
X = np.column_stack([panel.station_id.cat.codes] + [panel[c] for c in FEATS[1:]]).astype(np.float32)
FIT = dict(feature_name=FEATS, categorical_feature=[0])


def upto(ts):
    return panel.hour.searchsorted(pd.Timestamp(ts))


def ridge():
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["station_id", "hw", "dow", "month"]),
        ("num", StandardScaler(), NUM)])
    return make_pipeline(pre, Ridge(alpha=1.0))


# number of trees: early stopping on Nov-Dec 2024, model fitted on data before it
TREES = RES / "n_trees.json"
if not TREES.exists():
    tr, va = panel.iloc[:upto("2024-11-01")], panel.iloc[upto("2024-11-01"):upto("2025-01-01")]
    n_trees = {}
    for t in TARGETS:
        m = lgb.LGBMRegressor(n_estimators=2000, **LGB).fit(
            X[:len(tr)], tr[t], eval_set=[(X[len(tr):len(tr) + len(va)], va[t])], eval_metric="l1",
            callbacks=[lgb.early_stopping(50, verbose=False)], **FIT)
        n_trees[t] = m.best_iteration_
    TREES.write_text(json.dumps(n_trees))
n_trees = json.loads(TREES.read_text())
print("trees chosen on validation:", n_trees, flush=True)

FOLDS = DATA / "preds"
FOLDS.mkdir(exist_ok=True)
for start in pd.date_range("2025-01-01", "2025-12-01", freq="MS"):
    fold = FOLDS / f"{start:%Y-%m}.parquet"
    if fold.exists():
        continue
    a, b = upto(start), upto(start + pd.offsets.MonthBegin(1))
    tr, te = panel.iloc[:a], panel.iloc[a:b]
    out = te[["station_id", "hour"] + TARGETS].copy()
    for t in TARGETS:
        out[f"{t}_naive168"] = te[f"{t}_lag168"]
        out[f"{t}_mean4w"] = te[f"{t}_mean4w"]
        hist = tr.groupby(["station_id", "dow", "hod"], observed=True)[t].mean().rename("h")
        out[f"{t}_histmean"] = te.join(hist, on=["station_id", "dow", "hod"]).h.values
        sub = tr.sample(min(len(tr), 500_000), random_state=0)  # full window does not fit in 8 GB RAM
        out[f"{t}_ridge"] = np.clip(ridge().fit(sub, sub[t]).predict(te), 0, None)
        model = lgb.LGBMRegressor(n_estimators=n_trees[t], **LGB).fit(X[:a], tr[t], **FIT)
        out[f"{t}_lgbm"] = model.predict(X[a:b])
        if start.month == 12:
            imp = pd.Series(model.booster_.feature_importance("gain"), FEATS)
            (imp / imp.sum()).sort_values(ascending=False).to_csv(RES / f"importance_{t}.csv", header=["gain_share"])
    out.to_parquet(fold, index=False)
    print(start.strftime("%Y-%m"), "done, train rows:", len(tr), flush=True)

preds = pd.concat(pd.read_parquet(f) for f in sorted(FOLDS.glob("*.parquet")))
preds.to_parquet(DATA / "predictions.parquet", index=False)

MODELS = ["naive168", "mean4w", "histmean", "ridge", "lgbm"]
rows = []
for t in TARGETS + ["net"]:
    y = preds.arrivals - preds.departures if t == "net" else preds[t]
    for m in MODELS:
        p = preds[f"arrivals_{m}"] - preds[f"departures_{m}"] if t == "net" else preds[f"{t}_{m}"]
        e = y - p
        rows.append(dict(target=t, model=m, MAE=e.abs().mean(), RMSE=np.sqrt((e ** 2).mean()),
                         WAPE=e.abs().sum() / y.abs().sum(), R2=1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()))
metrics = pd.DataFrame(rows)
metrics.to_csv(RES / "metrics.csv", index=False)
print(metrics.round(3).to_string(index=False))
