"""Stream Citi Bike trip archives into memory and aggregate them to
hourly departures (total, by members, on electric bikes) and arrivals per station. Raw archives are never written to disk.

Usage: python 01_build_hourly.py 202401 202512        (NYC, inclusive range)
       python 01_build_hourly.py 202401 202401 JC-    (Jersey City prefix, for testing)
"""
import io
import re
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd
import pyarrow.csv as pacsv
import requests

BASE = "https://s3.amazonaws.com/tripdata/"
OUT = Path(__file__).resolve().parent.parent / "data" / "hourly"
COLS = ["started_at", "ended_at", "start_station_id", "end_station_id",
        "start_station_name", "start_lat", "start_lng", "member_casual", "rideable_type"]


def list_keys():
    xml = requests.get(BASE, timeout=60).text
    return re.findall(r"<Key>([^<]+\.zip)</Key>", xml)


class HttpFile(io.RawIOBase):
    """Seekable read-only view of a remote file via HTTP range requests,
    so zipfile can read the archive without holding it in memory or on disk."""
    AHEAD = 1 << 24

    def __init__(self, url):
        self.url, self.s = url, requests.Session()
        self.size = int(self.s.head(url, timeout=60).headers["Content-Length"])
        self.pos, self.start, self.buf = 0, 0, b""

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off + (0, self.pos, self.size)[whence]
        return self.pos

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        if self.pos < self.start or self.pos + n > self.start + len(self.buf):
            end = min(self.size, self.pos + max(n, self.AHEAD)) - 1
            for attempt in range(5):
                try:
                    r = self.s.get(self.url, timeout=120,
                                   headers={"Range": f"bytes={self.pos}-{end}"})
                    r.raise_for_status()
                    break
                except requests.RequestException:
                    if attempt == 4:
                        raise
                    time.sleep(10)
            self.start, self.buf = self.pos, r.content
        o = self.pos - self.start
        self.pos += n
        return self.buf[o:o + n]


def fetch(key):
    return HttpFile(BASE + key)


def csv_members(zf):
    """Yield open CSV streams, descending into nested zips."""
    for name in zf.namelist():
        if name.startswith("__MACOSX") or name.endswith("/"):
            continue
        if name.endswith(".csv"):
            with zf.open(name) as f:
                yield f
        elif name.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(zf.read(name))) as inner:
                yield from csv_members(inner)


def aggregate(stream):
    reader = pacsv.open_csv(
        stream,
        read_options=pacsv.ReadOptions(block_size=1 << 26),
        convert_options=pacsv.ConvertOptions(
            include_columns=COLS,
            column_types={"start_station_id": "string", "end_station_id": "string",
                          "started_at": "string", "ended_at": "string"}),
    )
    dep, arr, st, n = [], [], [], 0
    for batch in reader:
        df = batch.to_pandas()
        n += len(df)
        # "2024-01-22 18:43:19.012" -> hour
        df["dh"] = pd.to_datetime(df["started_at"].str[:13], format="%Y-%m-%d %H")
        df["ah"] = pd.to_datetime(df["ended_at"].str[:13], format="%Y-%m-%d %H")
        df["member"] = df.member_casual == "member"
        df["electric"] = df.rideable_type == "electric_bike"
        dep.append(df.groupby(["start_station_id", "dh"]).agg(
            departures=("member", "size"), departures_member=("member", "sum"),
            departures_electric=("electric", "sum")))
        arr.append(df.groupby(["end_station_id", "ah"]).size())
        st.append(df.groupby("start_station_id").agg(
            name=("start_station_name", "first"), lat=("start_lat", "mean"),
            lng=("start_lng", "mean"), trips=("start_lat", "size")))
    return dep, arr, st, n


def process(key, tag):
    with zipfile.ZipFile(fetch(key)) as zf:
        dep, arr, st, n = [], [], [], 0
        for f in csv_members(zf):
            d, a, s, k = aggregate(f)
            dep += d; arr += a; st += s; n += k
    dep = pd.concat(dep).groupby(level=[0, 1]).sum()
    arr = pd.concat(arr).groupby(level=[0, 1]).sum().rename("arrivals")
    dep.index.names = arr.index.names = ["station_id", "hour"]
    hourly = pd.concat([dep, arr], axis=1).fillna(0).astype("int32").reset_index()
    hourly = hourly[hourly.station_id.str.len() > 0]  # trips without a dock
    st = pd.concat(st).reset_index().rename(columns={"start_station_id": "station_id"})
    st["w_lat"], st["w_lng"] = st.lat * st.trips, st.lng * st.trips
    st = st.groupby("station_id").agg(name=("name", "first"), w_lat=("w_lat", "sum"),
                                      w_lng=("w_lng", "sum"), trips=("trips", "sum"))
    st["lat"], st["lng"] = st.w_lat / st.trips, st.w_lng / st.trips
    st = st[["name", "lat", "lng", "trips"]].reset_index()
    hourly.to_parquet(OUT / f"{tag}.parquet", index=False)
    st.to_parquet(OUT / f"{tag}_stations.parquet", index=False)
    print(f"{tag}: {n:,} trips, {hourly.departures.sum():,} departures with station, "
          f"{len(st)} stations, {len(hourly):,} rows", flush=True)


def main():
    first, last = sys.argv[1], sys.argv[2]
    prefix = sys.argv[3] if len(sys.argv) > 3 else ""
    OUT.mkdir(parents=True, exist_ok=True)
    for key in sorted(list_keys()):
        m = re.fullmatch(re.escape(prefix) + r"(\d{6})-citibike-tripdata(\.csv)?\.zip", key)
        if not m or not first <= m.group(1) <= last:
            continue
        tag = prefix + m.group(1)
        if (OUT / f"{tag}.parquet").exists():
            print(f"{tag}: skip (done)", flush=True)
            continue
        process(key, tag)


if __name__ == "__main__":
    main()
