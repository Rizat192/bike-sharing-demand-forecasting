"""Start-of-day stock logic shared by the imbalance scripts.
Arrays are stations x days (x 24 hours); c is capacity with shape stations x 1.
  D  peak deficit = bikes that must be in stock at 00:00 to serve every departure
  S  peak surplus = free docks that must be available at 00:00 to accept every arrival
Assumptions: observed trips equal demand, no rebalancing during the day,
capacity is the current GBFS value (median for stations without a match)."""
import numpy as np
import pandas as pd

from config import DATA


def load_capacity(stations):
    cap = pd.read_parquet(DATA / "stations.parquet").capacity
    cap = cap.where(cap > 0)
    return cap.fillna(cap.median()).reindex(stations).to_numpy()[:, None]


def peaks(net):
    cum = net.cumsum(axis=2)
    return np.maximum(0, -cum.min(axis=2)), np.maximum(0, cum.max(axis=2))


def label(D, S, c):
    """0 balanced, 1 deficit risk, 2 surplus risk: half of the docks would not be enough."""
    return np.where(D > 0.5 * c, 1, np.where(S > 0.5 * c, 2, 0))


def midpoint(D, S, c):
    """Middle of the feasible stock range [D, c - S]."""
    return np.clip((D + c - S) / 2, 0, c)


def simulate(s0, dep, arr, c):
    """Play the observed hourly trips; return unserved departures and blocked arrivals."""
    s, lost, blocked = np.clip(s0, 0, c).astype(float), 0.0, 0.0
    for h in range(dep.shape[2]):
        s = s + arr[:, :, h] - dep[:, :, h]
        lost += np.maximum(0, -s).sum()
        blocked += np.maximum(0, s - c).sum()
        s = np.clip(s, 0, c)
    return lost, blocked


def failed(s0, dep, arr, c):
    """Failed trips (unserved departures + blocked arrivals) per station and day."""
    s, fail = np.clip(s0, 0, c).astype(float), np.zeros(dep.shape[:2])
    for h in range(dep.shape[2]):
        s = s + arr[:, :, h] - dep[:, :, h]
        fail += np.maximum(0, -s) + np.maximum(0, s - c)
        s = np.clip(s, 0, c)
    return fail


def optimal_stock(dep, arr, c):
    """Start-of-day stock with the fewest failed trips for the trips that actually
    happened (known only afterwards): the best any forecast could achieve."""
    best = np.full(dep.shape[:2], np.inf)
    first, last = np.zeros(dep.shape[:2]), np.zeros(dep.shape[:2])
    for s0 in range(int(c.max()) + 1):
        s, fail = np.minimum(float(s0), c) * np.ones(dep.shape[:2]), np.zeros(dep.shape[:2])
        for h in range(dep.shape[2]):
            s = s + arr[:, :, h] - dep[:, :, h]
            fail += np.maximum(0, -s) + np.maximum(0, s - c)
            s = np.clip(s, 0, c)
        fail = np.where(s0 <= c, fail, np.inf)
        better = fail < best - 1e-9
        first = np.where(better, s0, first)
        last = np.where(better | (fail <= best + 1e-9), s0, last)
        best = np.minimum(best, fail)
    return (first + last) / 2  # centre of the optimal range
