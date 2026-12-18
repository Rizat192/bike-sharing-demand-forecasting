"""Accuracy versus forecast horizon. The day-ahead model only knows demand up to
t-24; an intraday model issued h hours ahead also knows the hours up to t-h.
For h in 1, 3, 6: add the recent demand and its ratio to the usual level.
Single split to keep it cheap: fit on 2024, test on all of 2025 (no refitting),
so h=24 here is slightly worse than the monthly refitted model of 05_train.py."""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from config import DATA, FEATURES, LGB, N_STATIONS, RES, TARGETS

panel = pd.read_parquet(DATA / "panel.parquet", columns=["hour"] + TARGETS + FEATURES)
n_hours = len(panel) // N_STATIONS
assert panel.hour.nunique() == n_hours and len(panel) == n_hours * N_STATIONS  # complete grid, sorted by hour
n_train = panel.hour.searchsorted(pd.Timestamp("2025-01-01"))
n_trees = json.loads((RES / "n_trees.json").read_text())


def shift(col, h):
    """Value of the same station h hours earlier."""
    a = panel[col].to_numpy(np.float32).reshape(n_hours, N_STATIONS)
    out = np.full_like(a, np.nan)
    out[h:] = a[:-h]
    return out.ravel()


def recent(h):
    """Demand of the last three known hours and its ratio to the 4-week level of those hours."""
    cols = {}
    for t in TARGETS:
        obs = [shift(t, h + k) for k in range(3)]
        usual = [shift(f"{t}_mean4w", h + k) for k in range(3)]
        cols[f"{t}_h{h}"] = obs[0]
        cols[f"{t}_h{h}_3h"] = np.mean(obs, axis=0)
        cols[f"{t}_h{h}_ratio"] = (np.sum(obs, axis=0) + 1) / (np.sum(usual, axis=0) + 1)
    return cols


base = np.column_stack([panel.station_id.cat.codes] + [panel[c] for c in FEATURES[1:]]).astype(np.float32)
y = {t: panel[t].to_numpy() for t in TARGETS}
OUT = RES / "horizons.csv"
rows = pd.read_csv(OUT).to_dict("records") if OUT.exists() else []  # finished horizons are kept
for h in (24, 6, 3, 1):
    if any(r["horizon_h"] == h for r in rows):
        continue
    extra = recent(h) if h < 24 else {}
    X = np.column_stack([base] + list(extra.values())) if extra else base
    names = FEATURES + list(extra)
    pred = {}
    for t in TARGETS:
        m = lgb.LGBMRegressor(n_estimators=n_trees[t], **LGB).fit(
            X[:n_train], y[t][:n_train], feature_name=names, categorical_feature=[0])
        pred[t] = m.predict(X[n_train:])
    del X
    actual = {t: y[t][n_train:] for t in TARGETS}
    actual["net"], pred["net"] = actual["arrivals"] - actual["departures"], pred["arrivals"] - pred["departures"]
    for t in TARGETS + ["net"]:
        e = actual[t] - pred[t]
        rows.append(dict(horizon_h=h, target=t, MAE=np.abs(e).mean(), RMSE=np.sqrt((e ** 2).mean()),
                         WAPE=np.abs(e).sum() / np.abs(actual[t]).sum(),
                         R2=1 - (e ** 2).sum() / ((actual[t] - actual[t].mean()) ** 2).sum()))
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(pd.DataFrame(rows[-3:]).round(3).to_string(index=False), flush=True)
