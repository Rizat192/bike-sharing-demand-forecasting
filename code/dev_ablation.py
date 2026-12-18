"""Feature-group ablation on 2024 only (2025 stays untouched as the test year).
Train: Jan-Aug 2024, validation: Sep-Dec 2024, target: departures.
Each run adds one group to the base feature set; the last run uses all groups."""
import lightgbm as lgb
import numpy as np
import pandas as pd

from config import ALL, BASE, DATA, EXTRA, GROUPS, LGB, RES

panel = pd.read_parquet(DATA / "panel.parquet", columns=["hour", "departures"] + ALL,
                        filters=[("hour", "<", pd.Timestamp("2025-01-01"))])
n = panel.hour.searchsorted(pd.Timestamp("2024-09-01"))
y = panel.departures.to_numpy()
X = np.column_stack([panel.station_id.cat.codes] + [panel[c] for c in ALL[1:]]).astype(np.float32)
del panel

sets = {"base": BASE} | {f"base + {g}": BASE + GROUPS[g] for g in EXTRA} | {"all": ALL}
rows = []
for name, feats in sets.items():
    idx = [ALL.index(f) for f in feats]
    m = lgb.LGBMRegressor(n_estimators=3000, **LGB).fit(
        X[:n, idx], y[:n], eval_set=[(X[n:, idx], y[n:])], eval_metric="l1",
        callbacks=[lgb.early_stopping(50, verbose=False)],
        feature_name=feats, categorical_feature=[0])
    e = y[n:] - m.predict(X[n:, idx])
    rows.append(dict(features=name, n=len(feats), trees=m.best_iteration_,
                     MAE=np.abs(e).mean(), RMSE=np.sqrt((e ** 2).mean())))
    print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(RES / "ablation.csv", index=False)
