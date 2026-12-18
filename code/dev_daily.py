"""Variants of the daily model compared on 2024 only (2025 stays the test year).
Train: station-days before 2024-09-01, validation: Sep-Dec 2024.
Each variant yields a start-of-day stock; the score is the share of failed trips
when the observed trips of the validation days are simulated with that stock.
Usage: python dev_daily.py [text]   - run only variants whose name contains text."""
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

from config import RES
from daily import build
from stock import midpoint, simulate

d, G, ctx = build()
tr = d[d.date < "2024-09-01"]
va = d[(d.date >= "2024-09-01") & (d.date < "2025-01-01")]
dmask = (ctx["days"] >= pd.Timestamp("2024-09-01")) & (ctx["days"] < pd.Timestamp("2025-01-01"))
dep, arr, c = ctx["dep"][:, dmask], ctx["arr"][:, dmask], ctx["c"]
sq = (len(ctx["stations"]), dmask.sum())
trips = dep.sum() + arr.sum()
PARAMS = dict(learning_rate=0.05, num_leaves=31, min_child_samples=50, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=-1)
ONLY = sys.argv[1] if len(sys.argv) > 1 else ""
OUT = RES / "daily_dev.csv"
rows = pd.read_csv(OUT).to_dict("records") if ONLY and OUT.exists() else []


def predict(target, feats, halflife=None, resid=None, **obj):
    """halflife: weight of a training day halves every so many days back;
    resid: model the difference between the target and this column."""
    off_tr, off_va = (tr[resid], va[resid]) if resid else (0, 0)
    weight = 0.5 ** ((tr.date.max() - tr.date).dt.days / halflife) if halflife else None
    m = lgb.LGBMRegressor(n_estimators=4000, **(PARAMS | obj)).fit(
        tr[feats], tr[target] - off_tr, sample_weight=weight,
        eval_set=[(va[feats], va[target] - off_va)], eval_metric="l1",
        callbacks=[lgb.early_stopping(100, verbose=False)])
    return np.maximum(m.predict(va[feats]) + np.asarray(off_va), 0), m.best_iteration_


def score(name, s0, **info):
    lost, blocked = simulate(np.asarray(s0, float).reshape(sq), dep, arr, c)
    rows.append(dict(variant=name, failed_share=(lost + blocked) / trips, **info))
    print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)


def peaks_variant(name, feats, resid=False, **obj):
    if ONLY not in name:
        return
    Dp, nd = predict("D", feats, resid="D_mean4w" if resid else None, **obj)
    Sp, ns = predict("S", feats, resid="S_mean4w" if resid else None, **obj)
    score(name, midpoint(Dp.reshape(sq), Sp.reshape(sq), c), trees=f"{nd}/{ns}",
          MAE_D=np.abs(va.D - Dp).mean(), MAE_S=np.abs(va.S - Sp).mean())


def stock_variant(name, feats, **obj):
    if ONLY not in name:
        return
    sp, n = predict("stock", feats, **obj)
    score(name, np.minimum(sp.reshape(sq), c), trees=str(n), MAE_stock=np.abs(va.stock - sp).mean())


L1, L2 = dict(objective="quantile", alpha=0.5), dict(objective="regression")
if not ONLY:
    score("half capacity", np.broadcast_to(0.5 * c, sq))
    score("oracle: perfect D and S", midpoint(va.D.to_numpy().reshape(sq), va.S.to_numpy().reshape(sq), c))
    score("oracle: optimal stock", va.stock.to_numpy())

base = G["base"]
peaks_variant("D,S median | base", base, **L1)
peaks_variant("D,S mean (L2) | base", base, **L2)
peaks_variant("D,S poisson | base", base, objective="poisson")
peaks_variant("D,S median | base + shape", base + G["shape"], **L1)
peaks_variant("D,S median | base + weather_w", base + G["weather_w"], **L1)
stock_variant("stock median | base", base, **L1)
stock_variant("stock mean (L2) | base", base, **L2)
stock_variant("stock mean (L2) | base + shape", base + G["shape"], **L2)
if G["stack"]:
    peaks_variant("D,S median | base + stack", base + G["stack"], **L1)
    peaks_variant("D,S median | base + shape + stack", base + G["shape"] + G["stack"], **L1)
    stock_variant("stock mean (L2) | base + stack", base + G["stack"], **L2)
    everything = base + G["shape"] + G["weather_w"] + G["stack"]
    peaks_variant("D,S median | all", everything, **L1)
    stock_variant("stock mean (L2) | all", everything, **L2)

# second round, aimed at what the error analysis showed: Mondays and days after an abnormal day
best = base + G["shape"]
peaks_variant("v2 typed", best + G["typed"], **L1)
peaks_variant("v2 robust", best + G["robust"], **L1)
peaks_variant("v2 typed + robust", best + G["typed"] + G["robust"], **L1)
v2 = best + G["typed"] + G["robust"]
peaks_variant("v2 all | residual target", v2, resid=True, **L1)
peaks_variant("v2 all | halflife 90 d", v2, halflife=90, **L1)
peaks_variant("v2 all | halflife 180 d", v2, halflife=180, **L1)
peaks_variant("v2 all | 63 leaves", v2, num_leaves=63, **L1)
peaks_variant("v2 all | 15 leaves", v2, num_leaves=15, **L1)
peaks_variant("v2 all | min 20 per leaf", v2, min_child_samples=20, **L1)
peaks_variant("v2 all | min 150 per leaf", v2, min_child_samples=150, **L1)
peaks_variant("v2 all | lr 0.02", v2, learning_rate=0.02, **L1)
