"""Figures for the thesis, written to figures/ as vector PDF and PNG."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from pandas.tseries.holiday import USFederalHolidayCalendar

from config import DATA, RES, ROOT

FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#898781", "#e1e0d9"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": "#52514e", "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 2, "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight"})


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)


def hbars(ax, labels, values, highlight, fmt):
    colors = [BLUE if l == highlight else "#c3c2b7" for l in labels]
    ax.barh(labels, values, color=colors, height=0.6)
    for l, v in zip(labels, values):
        ax.text(v, l, " " + fmt.format(v), va="center", color=INK)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(values) * 1.15)


# 1. hourly profile by day type
p = pd.read_parquet(DATA / "panel.parquet", columns=["hod", "workday", "departures"])
prof = p.groupby(["workday", "hod"]).departures.mean().unstack(0)
fig, ax = plt.subplots(figsize=(6, 3))
ax.plot(prof.index, prof[1], color=BLUE, label="Working days")
ax.plot(prof.index, prof[0], color=ORANGE, label="Weekends and holidays")
ax.set(xlabel="Hour of day", ylabel="Mean departures per station per hour", xticks=range(0, 24, 3), ylim=0)
ax.legend()
save(fig, "hourly_profile")
del p

# 2. daily demand and temperature (two panels, no second axis)
g = pd.read_parquet(DATA / "grid.parquet", columns=["hour", "departures"])
daily = g.groupby(g.hour.dt.normalize()).departures.sum() / 1000
w = pd.read_parquet(DATA / "weather.parquet")
temp = w.groupby(w.hour.dt.normalize()).temperature_2m.max()
fig, (a, b) = plt.subplots(2, 1, figsize=(6.5, 4), sharex=True, height_ratios=[2, 1])
a.plot(daily.index, daily, color=BLUE, linewidth=1)
a.set(ylabel="Departures per day, thousand", ylim=0)
b.plot(temp.index, temp, color=ORANGE, linewidth=1)
b.set(ylabel="Daily max, °C")
save(fig, "daily_demand")
del g

# 3. hourly model comparison
m = pd.read_csv(RES / "metrics.csv")
names = {"naive168": "Same hour last week", "histmean": "Historical mean", "mean4w": "4-week mean",
         "ridge": "Ridge regression", "lgbm": "LightGBM"}
d = m[m.target == "departures"][["model", "MAE"]]
lstm = pd.read_csv(RES / "lstm.csv")
names["lstm"] = "LSTM (fitted once on 2024)"
d = pd.concat([d, pd.DataFrame({"model": ["lstm"], "MAE": lstm.MAE[lstm.target == "departures"]})])
d = d.sort_values("MAE", ascending=False)
fig, ax = plt.subplots(figsize=(6, 3))
hbars(ax, [names[x] for x in d.model], list(d.MAE), "LightGBM", "{:.2f}")
ax.set(xlabel="MAE of hourly departures, trips per station-hour (2025)")
save(fig, "model_comparison")

# 4. forecast against actual for one week at the busiest station
pr = pd.read_parquet(DATA / "predictions.parquet", columns=["station_id", "hour", "departures", "departures_lgbm"])
sid = pr.groupby("station_id", observed=True).departures.sum().idxmax()
wk = pr[(pr.station_id == sid) & (pr.hour >= "2025-09-15") & (pr.hour < "2025-09-22")]
name = pd.read_parquet(DATA / "stations.parquet").name[sid]
fig, ax = plt.subplots(figsize=(6.5, 3))
ax.plot(wk.hour, wk.departures, color=MUTED, linewidth=1.2, label="Observed")
ax.plot(wk.hour, wk.departures_lgbm, color=BLUE, label="Day-ahead forecast")
ax.set(ylabel="Departures per hour", ylim=0)
ax.set_title(name, loc="left", fontsize=9, pad=22)
ax.legend(ncols=2, loc="lower right", bbox_to_anchor=(1, 1))
fig.autofmt_xdate()
save(fig, "forecast_week")
del pr

# 5. accuracy against horizon
h = pd.read_csv(RES / "horizons.csv")
fig, ax = plt.subplots(figsize=(5, 3))
for t, color in (("departures", BLUE), ("arrivals", ORANGE)):
    s = h[h.target == t].sort_values("horizon_h", ascending=False)
    ax.plot(s.horizon_h.astype(str), s.MAE, color=color, marker="o", markersize=6, label=t.capitalize())
ax.set(xlabel="Forecast horizon, hours", ylabel="MAE, trips per station-hour", ylim=(0, 3.2))
ax.legend(loc="lower left")
save(fig, "horizons")

# 6. start-of-day stock simulation
s = pd.read_csv(RES / "simulation_daily.csv")
names = {"half capacity": "Half capacity", "same weekday last week: midpoint": "Same weekday last week",
         "mean of 4 same weekdays: midpoint": "Mean of 4 same weekdays",
         "hourly LightGBM, derived: midpoint": "Hourly LightGBM", "direct LightGBM, median: midpoint": "Daily LightGBM",
         "perfect forecast: midpoint": "Perfect forecast", "optimal stock (hindsight)": "Optimal stock (hindsight)"}
fig, ax = plt.subplots(figsize=(6, 3))
hbars(ax, [names[x] for x in s.strategy], list(s.failed_share * 100), "Daily LightGBM", "{:.2f}%")
ax.set(xlabel="Failed trips, % of all trips in 2025")
save(fig, "simulation")

# 7. where stations run empty or fill up
dd = pd.read_parquet(DATA / "predictions_daily.parquet", columns=["station_id", "D", "S"])
st = pd.read_parquet(DATA / "stations.parquet")
cap = st.capacity.where(st.capacity > 0).fillna(st.capacity.median())
press = (dd.groupby("station_id").S.mean() - dd.groupby("station_id").D.mean()) / cap
lim = np.abs(press).quantile(0.95)
cmap = LinearSegmentedColormap.from_list("div", [ORANGE, "#f0efec", BLUE])
fig, ax = plt.subplots(figsize=(4.2, 5.5))
sc = ax.scatter(st.lng, st.lat, c=press.reindex(st.index), cmap=cmap, vmin=-lim, vmax=lim, s=22,
                edgecolors="#898781", linewidths=0.3)
ax.set(xlabel="Longitude", ylabel="Latitude", aspect=1 / np.cos(np.radians(40.75)))
ax.xaxis.set_major_locator(plt.MaxNLocator(3))
cb = fig.colorbar(sc, ax=ax, shrink=0.7)
cb.set_label("Mean daily peak surplus minus deficit, share of capacity\n(orange: runs empty, blue: fills up)")
cb.outline.set_visible(False)
save(fig, "station_map")

# 8. daily deficit forecast with its interval for one station
q = pd.read_parquet(DATA / "predictions_daily.parquet")
sid = q.groupby("station_id").D.mean().sort_values().index[len(st) * 3 // 4]
one = q[(q.station_id == sid) & (q.date >= "2025-09-01") & (q.date < "2025-11-01")]
fig, ax = plt.subplots(figsize=(6.5, 3))
ax.fill_between(one.date, one.D_lo, one.D_hi, color="#cde2fb", linewidth=0, label="80% interval")
ax.plot(one.date, one["D_q0.5"], color=BLUE, label="Forecast (median)")
ax.plot(one.date, one.D, color=INK, linewidth=0, marker="o", markersize=3, label="Observed")
ax.set(ylabel="Peak deficit, bikes", ylim=0)
ax.set_title(st.name[sid], loc="left", fontsize=9, pad=22)
ax.legend(ncols=3, loc="lower right", bbox_to_anchor=(1, 1))
fig.autofmt_xdate()
save(fig, "deficit_interval")

# 9. who rides when: members and casual riders, working days and other days
g = pd.read_parquet(DATA / "grid.parquet", columns=["hour", "departures", "departures_member", "departures_electric"])
g = g.groupby("hour").sum()
hol = USFederalHolidayCalendar().holidays(g.index.min(), g.index.max())
work = (g.index.dayofweek < 5) & ~g.index.normalize().isin(hol)
g["casual"] = g.departures - g.departures_member
fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.8), sharey=True)
for ax, mask, title in ((axes[0], work, "Working days"), (axes[1], ~work, "Weekends and holidays")):
    prof = g[mask].groupby(g.index[mask].hour)[["departures_member", "casual"]].mean() / 1000
    ax.plot(prof.index, prof.departures_member, color=BLUE, label="Members")
    ax.plot(prof.index, prof.casual, color=ORANGE, label="Casual riders")
    ax.set_title(title, loc="left", fontsize=9)
    ax.set(xlabel="Hour of day", xticks=range(0, 24, 6), ylim=0)
axes[0].set_ylabel("Departures per hour, thousand")
axes[0].legend()
save(fig, "rider_types")

# 10. share of members and of electric bikes by month
mon = g.groupby(g.index.to_period("M")).sum()
fig, ax = plt.subplots(figsize=(6, 2.8))
x = mon.index.to_timestamp()
ax.plot(x, 100 * mon.departures_member / mon.departures, color=BLUE, label="Trips by members")
ax.plot(x, 100 * mon.departures_electric / mon.departures, color=ORANGE, label="Trips on electric bikes")
ax.set(ylabel="Share of departures, %", ylim=(0, 100))
ax.legend(loc="lower left")
save(fig, "shares")

# 11. one restocking per day against two
one = pd.read_csv(RES / "simulation_daily.csv").set_index("strategy").failed_share
two = pd.read_csv(RES / "midday.csv").set_index("strategy").failed_share
bars = {"One restocking, half capacity": one["half capacity"],
        "One restocking, daily LightGBM": one["direct LightGBM, median: midpoint"],
        "Two restockings, afternoon forecast at 00:00": two["LightGBM, afternoon forecast made at 00:00"],
        "Two restockings, afternoon forecast at 13:00": two["LightGBM, afternoon forecast made at 13:00"],
        "Two restockings, perfect forecast": two["perfect forecast"]}
fig, ax = plt.subplots(figsize=(6.5, 2.6))
hbars(ax, list(bars), [100 * v for v in bars.values()], "Two restockings, afternoon forecast at 13:00", "{:.2f}%")
ax.set(xlabel="Failed trips, % of all trips in 2025")
save(fig, "midday_restock")
print(sorted(f.name for f in FIG.glob("*.png")))
