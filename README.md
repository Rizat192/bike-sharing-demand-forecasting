# Bike-sharing demand forecasting to support bicycle redistribution

Diploma work, Astana IT University. Day-ahead forecasts of Citi Bike (New York) demand
for the 200 busiest stations, turned into a stock recommendation per station.

Built from 90 million Citi Bike trip records (2024-2025). Setting each station's morning stock
from the daily LightGBM forecast cuts failed trips in the simulation from 1.95% to 0.82% (58% fewer)
compared with filling every station to half capacity.

![Failed trips in the simulation by stocking strategy](figures/simulation.png)

## Layout

| Path | Content |
|---|---|
| `code/` | pipeline scripts and shared modules |
| `data/` | generated data (not in git, rebuilt by the pipeline) |
| `results/` | metric tables (CSV) |
| `results_observed_weather/` | results of an earlier run that used observed instead of forecast weather |
| `figures/` | figures (PDF and PNG) |

## Pipeline

```mermaid
flowchart TD
    A[Citi Bike trip archives 2024-2025] -->|01_build_hourly| B[hourly departures and arrivals per station]
    W[Open-Meteo day-ahead weather forecasts] -->|02_weather| C[hourly weather]
    B -->|03_build_dataset| D[panel: 200 stations x hours, lags, calendar, weather]
    C --> D
    G[GBFS station feed] -->|04_capacity| E[station capacity]
    D -->|05_train| F[hourly forecasts 2025, 5 models]
    F -->|06_imbalance| H[stock from hourly forecasts, simulation]
    B -->|07_daily_imbalance| I[daily peak deficit and surplus, intervals, simulation]
    B -->|09_midday_restock| M[two restockings per day, simulation]
    B -->|10_lstm| L[LSTM baseline]
    E --> H
    E --> I
    E --> M
    D -->|08_horizons| J[accuracy by horizon]
    F --> K[11_figures]
    I --> K
    M --> K
    L --> K
```

## Running

Python 3.12, from the `code/` folder.

```
pip install -r ../requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu
python run_all.py
```

`run_all.py` runs the steps in order and retries a failed step; long steps keep their finished
months in `data/`, so a crash costs one month. `python run_all.py 5` starts from step 5.
To recompute from scratch delete `data/`, `results/n_trees*.json` and `results/horizons.csv`.

| Step | Script | Time on a laptop |
|---|---|---|
| 1 | `01_build_hourly.py 202401 202512` | 2-3 h, about 17 GB of traffic, archives are streamed, not stored |
| 2 | `02_weather.py` | seconds |
| 3 | `03_build_dataset.py` | 1 min |
| 4 | `04_capacity.py` | seconds |
| 5 | `05_train.py` | 35 min |
| 6 | `06_imbalance.py` | seconds |
| 7 | `07_daily_imbalance.py` | 20 min |
| 8 | `08_horizons.py` | 15 min |
| 9 | `09_midday_restock.py` | 25 min |
| 10 | `10_lstm.py` | 20 min |
| 11 | `11_figures.py` | 1 min |
| 12 | `12_diagnostics.py` | 1 min, noise floor, unavoidable failures, bootstrap intervals |

Model selection used 2024 only (2025 is the test year): `dev_ablation.py` (hourly feature groups),
`dev_tune.py` (hourly LightGBM settings), `dev_daily.py` (daily model variants; its stacking
variants need `05b_oof_2024.py`).

Shared modules: `config.py` (paths, feature groups, settings, caches), `stock.py` (peak deficit and
surplus, stock rule, simulation), `daily.py` (station-day table).

## Method

The forecast for a whole day is issued at 00:00, so every demand feature is at least 24 hours old,
and the weather is the forecast that was issued one day ahead.
Evaluation is rolling: for each month of 2025 the models are fitted on all earlier data.

Hourly models: same hour last week, 4-week mean, historical mean, ridge regression, LightGBM (Poisson),
and an LSTM fitted once on 2024.

Daily model: LightGBM quantile regression that predicts, per station and day, the peak deficit D
(bikes needed in stock at 00:00) and peak surplus S (free docks needed at 00:00). The recommended
stock is the middle of the feasible range [D, capacity - S]. The 10-90% interval is corrected with
conformal offsets from the previous 61 days.

Simulation: observed trips of 2025 are replayed hour by hour from the recommended stock;
a departure from an empty station or an arrival at a full one counts as a failed trip.
With two restockings the stock is set again at 13:00 from a forecast for the afternoon.

## Results (2025, 200 stations)

Hourly departures, MAE in trips per station-hour:

| Model | MAE | R2 |
|---|---|---|
| Same hour last week | 4.27 | 0.51 |
| Historical mean | 4.16 | 0.57 |
| 4-week mean | 3.61 | 0.65 |
| LSTM (fitted once on 2024) | 3.34 | 0.70 |
| Ridge regression | 3.28 | 0.73 |
| LightGBM | 2.97 | 0.77 |
| LightGBM fitted once on 2024 (reference for the LSTM) | 2.98 | 0.77 |

With observed instead of forecast weather LightGBM reaches 2.88, so observed weather
overstates the accuracy by 3%. The error of pure Poisson noise at these demand levels is about 2.1.
Forecasting 1 hour ahead instead of 24 lowers the MAE only to 2.68.

Failed trips in the simulation, one restocking at 00:00:

| Start-of-day stock | Failed trips |
|---|---|
| Half capacity | 1.95% |
| Mean of 4 same weekdays | 1.05% |
| Hourly LightGBM | 1.03% |
| Daily LightGBM | 0.82% |
| Perfect forecast | 0.59% |
| Optimal stock (hindsight) | 0.57% |

Daily model: MAE of peak deficit 6.0 bikes (hourly-derived 8.2), interval coverage 80.6% (nominal 80%).

Two restockings, 00:00 and 13:00:

| Stock | Failed trips |
|---|---|
| Half capacity at both moments | 2.88% |
| Mean of 4 same weekdays | 0.88% |
| LightGBM, afternoon forecast made at 00:00 | 0.71% |
| LightGBM, afternoon forecast made at 13:00 | 0.68% |
| Perfect forecast | 0.47% |
| Optimal stock (hindsight) | 0.46% |

## Limitations

- Observed trips are treated as demand; trips lost at empty or full stations are not visible.
- Restocking is assumed to be free and instantaneous; the operator's real rebalancing is not in the data.
- Capacity is the current GBFS value; the median is used for 13 stations without a valid match.
- Only stations active in all 24 months are included (34% of all departures).
- The weather forecast archive starts on 2024-01-19; earlier hours use observed weather (lags only).
- The ridge baseline is fitted on a 500,000-row sample of each training window (memory limit).
- The LSTM is fitted once and not refitted monthly, unlike the other models.
