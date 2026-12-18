"""LightGBM settings compared on 2024 only (train Jan-Aug, validation Sep-Dec),
target: departures, features: config.SELECTED."""
import lightgbm as lgb
import numpy as np
import pandas as pd

from config import DATA, LGB, RES, SELECTED

panel = pd.read_parquet(DATA / "panel.parquet", columns=["hour", "departures"] + SELECTED,
                        filters=[("hour", "<", pd.Timestamp("2025-01-01"))])
n = panel.hour.searchsorted(pd.Timestamp("2024-09-01"))
y = panel.departures.to_numpy()
X = np.column_stack([panel.station_id.cat.codes] + [panel[c] for c in SELECTED[1:]]).astype(np.float32)
del panel

configs = {
    "default (lr 0.1, 63 leaves)": {},
    "lr 0.05": dict(learning_rate=0.05),
    "lr 0.05, 127 leaves, min 200": dict(learning_rate=0.05, num_leaves=127, min_child_samples=200),
    "lr 0.05, 255 leaves, min 300": dict(learning_rate=0.05, num_leaves=255, min_child_samples=300),
    "lr 0.05, 31 leaves": dict(learning_rate=0.05, num_leaves=31),
    "lr 0.05, tweedie 1.2": dict(learning_rate=0.05, objective="tweedie", tweedie_variance_power=1.2),
    "lr 0.05, L2 reg 10": dict(learning_rate=0.05, reg_lambda=10),
}
rows = []
for name, over in configs.items():
    m = lgb.LGBMRegressor(n_estimators=5000, **(LGB | over)).fit(
        X[:n], y[:n], eval_set=[(X[n:], y[n:])], eval_metric="l1",
        callbacks=[lgb.early_stopping(50, verbose=False)],
        feature_name=SELECTED, categorical_feature=[0])
    e = y[n:] - m.predict(X[n:])
    rows.append(dict(config=name, trees=m.best_iteration_, MAE=np.abs(e).mean(),
                     RMSE=np.sqrt((e ** 2).mean())))
    print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(RES / "tuning.csv", index=False)
