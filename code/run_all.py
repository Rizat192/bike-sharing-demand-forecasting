"""Run the whole pipeline in order. A failed step is retried (the long steps keep
their finished pieces), which matters on a machine that runs out of memory.
Usage: python run_all.py [first_step]   - first_step is the 1-based position in STEPS."""
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

STEPS = [
    ["01_build_hourly.py", "202401", "202512"],
    ["02_weather.py"],
    ["03_build_dataset.py"],
    ["04_capacity.py"],
    ["05_train.py"],
    ["06_imbalance.py"],
    ["07_daily_imbalance.py"],
    ["08_horizons.py"],
    ["09_midday_restock.py"],
    ["10_lstm.py"],
    ["11_figures.py"],
    ["12_diagnostics.py"],
]
ATTEMPTS = 6
here = Path(__file__).resolve().parent
first = int(sys.argv[1]) if len(sys.argv) > 1 else 1

for i, step in enumerate(STEPS, 1):
    if i < first:
        continue
    for attempt in range(1, ATTEMPTS + 1):
        print(f"[{datetime.now():%H:%M}] step {i} {step[0]} attempt {attempt}", flush=True)
        if subprocess.run([sys.executable, "-u", "-W", "ignore", *step], cwd=here).returncode == 0:
            break
        time.sleep(60)
    else:
        sys.exit(f"step {i} {step[0]} failed {ATTEMPTS} times")
print(f"[{datetime.now():%H:%M}] all steps finished", flush=True)
