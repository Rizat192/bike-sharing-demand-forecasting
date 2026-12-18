"""Neural baseline: one LSTM for all stations, same day-ahead setting as LightGBM.
Input: the last 168 hours of a station (departures, arrivals, calendar, weather).
Output: departures and arrivals for each of the next 24 hours, from the final LSTM
state, a station embedding and the calendar and weather of the target hour.
Counts are divided by the station's mean 2024 demand; loss is the Poisson deviance.
Fitted once on 2024 and tested on all of 2025 without refitting, so the fair
reference is the LightGBM row with horizon 24 in results/horizons.csv."""
import numpy as np
import pandas as pd
import torch
from pandas.tseries.holiday import USFederalHolidayCalendar
from torch import nn

from config import DATA, RES, TARGETS
from stock import load_capacity, midpoint, peaks, simulate

torch.manual_seed(0)
np.random.seed(0)
PAST, EPOCHS, BATCH = 168, 30, 256

grid = pd.read_parquet(DATA / "grid.parquet", columns=["station_id", "hour"] + TARGETS)
grid["station_id"] = grid.station_id.astype(str)
grid = grid.sort_values(["station_id", "hour"])
stations, hours = grid.station_id.unique(), pd.DatetimeIndex(grid.hour.unique())
S, T = len(stations), len(hours)
y = grid[TARGETS].to_numpy(np.float32).reshape(S, T, 2)
del grid

# covariates per hour: calendar and weather, standardised with 2024 statistics
w = pd.read_parquet(DATA / "weather.parquet").set_index("hour").reindex(hours)
hol = USFederalHolidayCalendar().holidays(hours.min(), hours.max())
holiday = hours.normalize().isin(hol)
cal = np.column_stack([np.sin(2 * np.pi * hours.hour / 24), np.cos(2 * np.pi * hours.hour / 24),
                       np.sin(2 * np.pi * hours.dayofweek / 7), np.cos(2 * np.pi * hours.dayofweek / 7),
                       (hours.dayofweek < 5) & ~holiday, holiday])
is24 = hours < "2025-01-01"
wx = (w - w[is24].mean()) / w[is24].std()
cov = torch.tensor(np.column_stack([cal, wx.to_numpy()]), dtype=torch.float32)  # T x 11
scale = torch.tensor(y[:, is24].mean(axis=1).mean(axis=1, keepdims=True) + 1e-3)  # S x 1
yt = torch.tensor(y)
yn = yt / scale[:, :, None]

midnights = np.flatnonzero(hours.hour == 0)
day_of = pd.DatetimeIndex(hours[midnights])


def samples(first, last):
    """All (station, midnight index) pairs for forecast days in [first, last)."""
    t0 = midnights[(day_of >= first) & (day_of < last) & (midnights >= PAST)]
    return torch.tensor(np.stack(np.meshgrid(np.arange(S), t0, indexing="ij"), -1).reshape(-1, 2))


def batch(idx):
    s, t0 = idx[:, 0], idx[:, 1]
    past = t0[:, None] + torch.arange(-PAST, 0)
    future = t0[:, None] + torch.arange(24)
    x = torch.cat([yn[s[:, None], past], cov[past]], dim=2)
    return s, x, cov[future], yt[s[:, None], future]


class Net(nn.Module):
    def __init__(self, hidden=64, emb=16):
        super().__init__()
        self.emb = nn.Embedding(S, emb)
        self.lstm = nn.LSTM(2 + cov.shape[1], hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + emb + cov.shape[1], 64), nn.ReLU(), nn.Linear(64, 2))

    def forward(self, s, x, fut):
        state = self.lstm(x)[1][0][-1]
        ctx = torch.cat([state, self.emb(s)], dim=1)[:, None, :].expand(-1, 24, -1)
        rate = nn.functional.softplus(self.head(torch.cat([ctx, fut], dim=2)))
        return rate * scale[s][:, :, None]  # back to trips per hour


def predict(net, idx):
    net.eval()
    with torch.no_grad():
        return torch.cat([net(*batch(idx[i:i + 2048])[:3]) for i in range(0, len(idx), 2048)])


def fit(idx, epochs, val=None):
    net, loss_fn = Net(), nn.PoissonNLLLoss(log_input=False)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    best, best_epoch = np.inf, 0
    for epoch in range(1, epochs + 1):
        net.train()
        for i in torch.randperm(len(idx)).split(BATCH):
            s, x, fut, target = batch(idx[i])
            opt.zero_grad()
            loss_fn(net(s, x, fut), target).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        if val is not None:
            mae = (predict(net, val) - batch(val)[3]).abs().mean().item()
            print(f"epoch {epoch}: validation MAE {mae:.3f}", flush=True)
            if mae < best - 1e-3:
                best, best_epoch = mae, epoch
            elif epoch - best_epoch >= 4:
                break
    return net, best_epoch


# number of epochs from Nov-Dec 2024, then a fresh fit on all of 2024
_, n_epochs = fit(samples("2024-01-01", "2024-11-01"), EPOCHS, val=samples("2024-11-01", "2025-01-01"))
print("epochs:", n_epochs, flush=True)
net, _ = fit(samples("2024-01-01", "2025-01-01"), n_epochs)

test = samples("2025-01-01", "2026-01-01")
pred = predict(net, test).numpy().reshape(S, -1, 24, 2)
actual = batch(test)[3].numpy().reshape(S, -1, 24, 2)
rows = []
for name, a, p in (("departures", actual[..., 0], pred[..., 0]), ("arrivals", actual[..., 1], pred[..., 1]),
                   ("net", actual[..., 1] - actual[..., 0], pred[..., 1] - pred[..., 0])):
    e = a - p
    rows.append(dict(target=name, MAE=np.abs(e).mean(), RMSE=np.sqrt((e ** 2).mean()),
                     WAPE=np.abs(e).sum() / np.abs(a).sum(), R2=1 - (e ** 2).sum() / ((a - a.mean()) ** 2).sum()))
c = load_capacity(stations)
lost, blocked = simulate(midpoint(*peaks(pred[..., 1] - pred[..., 0]), c), actual[..., 0], actual[..., 1], c)
out = pd.DataFrame(rows)
out["failed_share_from_stock"] = (lost + blocked) / actual.sum()
out.to_csv(RES / "lstm.csv", index=False)
print(out.round(4).to_string(index=False))
