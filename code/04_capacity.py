"""Add dock capacity from the Citi Bike GBFS feed to data/stations.parquet.
The feed is a current snapshot (not historical); short_name equals station_id."""
from pathlib import Path

import pandas as pd
import requests

PATH = Path(__file__).resolve().parent.parent / "data" / "stations.parquet"
feed = requests.get("https://gbfs.citibikenyc.com/gbfs/en/station_information.json",
                    timeout=60).json()["data"]["stations"]
cap = pd.DataFrame(feed)[["short_name", "capacity"]].drop_duplicates("short_name")
cap = cap.set_index("short_name").capacity
st = pd.read_parquet(PATH).drop(columns="capacity", errors="ignore")
st["capacity"] = st.index.map(cap)
st.to_parquet(PATH)
print(f"{st.capacity.notna().sum()} of {len(st)} stations matched")
print(st.capacity.describe())
print(st[st.capacity.isna()])
