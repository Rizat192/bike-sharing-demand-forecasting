"""Out-of-fold hourly LightGBM forecasts for May-Dec 2024, produced with the same
rolling monthly scheme as 05_train.py. The daily model (07) uses hourly forecasts
as input features, so its 2024 training rows need forecasts that were not fitted
on the days they describe. Tree counts are reused from 05_train.py."""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from config import DATA, FEATURES, LGB, RES, TARGETS

panel = pd.read_parquet(DATA / "panel.parquet", columns=["hour"] + TARGETS + FEATURES,
                        filters=[("hour", "<", pd.Timestamp("2025-01-01"))])
X = np.column_stack([panel.station_id.cat.codes] + [panel[c] for c in FEATURES[1:]]).astype(np.float32)
n_trees = json.loads((RES / "n_trees.json").read_text())
upto = lambda ts: panel.hour.searchsorted(pd.Timestamp(ts))

FOLDS = DATA / "preds_2024"
FOLDS.mkdir(exist_ok=True)
for start in pd.date_range("2024-05-01", "2024-12-01", freq="MS"):
    fold = FOLDS / f"{start:%Y-%m}.parquet"
    if fold.exists():
        continue
    a, b = upto(start), upto(start + pd.offsets.MonthBegin(1))
    out = panel.iloc[a:b][["station_id", "hour"]].copy()
    for t in TARGETS:
        model = lgb.LGBMRegressor(n_estimators=n_trees[t], **LGB).fit(
            X[:a], panel[t].to_numpy()[:a], feature_name=FEATURES, categorical_feature=[0])
        out[f"{t}_lgbm"] = model.predict(X[a:b])
    out.to_parquet(fold, index=False)
    print(f"{start:%Y-%m} done, train rows: {a}", flush=True)

pd.concat(pd.read_parquet(f) for f in sorted(FOLDS.glob("*.parquet"))).to_parquet(
    DATA / "predictions_2024.parquet", index=False)
