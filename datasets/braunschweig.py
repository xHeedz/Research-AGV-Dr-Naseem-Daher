"""
DLR Urban Traffic dataset, version 1.2.0: one intersection with traffic lights in Braunschweig, 24 September 2023, 96
files of 15 minutes (doi 10.5281/zenodo.14773161, CC BY-NC-SA 4.0). Measured as inD (datasets/levelx_urban.py).

The class of a road user is the one with the highest mean probability. Vehicles are grouped by the quarter of an hour in
which they are first seen, the unit that is divided into fitting and test vehicles.
"""
import numpy as np
import pandas as pd

from datasets.levelx_urban import PARKED_KMH, SCORED
from datasets.pneuma import per_second as positions_per_second

TYPE = {"bicycle": "Bicycle", "motorbike": "Motorcycle", "car": "Car", "van": "Medium Vehicle", "truck": "Heavy Vehicle"}
CLASSES = ["pedestrian"] + list(TYPE)
START = pd.Timestamp("2023-09-24", tz="UTC")
LIMIT_KMH = 50.0                             # general limit in German towns


def _read(archive, name):
    """latest frame at or up to 0.1 s before every whole second, and the summed class probabilities of one file"""
    probability = ["classifications_" + c for c in CLASSES]
    d = pd.read_csv(archive.open(name), usecols=["timestamp", "id", "center_easting", "center_northing", "velocity_easting",
                                                 "velocity_northing"] + probability)
    when = (pd.to_datetime(d["timestamp"], format="ISO8601", utc=True) - START).dt.total_seconds()
    d["t"] = np.ceil(when - 1e-3)
    d["away"] = d["t"] - when
    d["speed_kmh"] = np.hypot(d["velocity_easting"], d["velocity_northing"]) * 3.6
    votes = d.groupby("id")[probability].sum()
    d = d[d["away"] <= 0.1].sort_values("away").drop_duplicates(["id", "t"])
    return d[["id", "t", "center_easting", "center_northing", "speed_kmh"]], votes


def per_second(archive):
    """archive: the opened zip file; one row per scored vehicle and second"""
    names = sorted(n for n in archive.namelist() if "/trajectories/" in n and n.endswith(".csv"))
    rows, votes = zip(*[_read(archive, n) for n in names])
    d = pd.concat(rows).drop_duplicates(["id", "t"])
    votes = pd.concat(votes).groupby(level=0).sum()
    d["type"] = d["id"].map(votes.idxmax(axis=1).str.replace("classifications_", "")).map(TYPE)
    d = d[d["type"].notna()]
    d = d.sort_values(["id", "t"])
    d["moved"] = d.groupby("id")["speed_kmh"].cummax() >= PARKED_KMH
    drives = d.loc[d["moved"], "id"].unique()
    quarter = d.groupby("id")["t"].min() // 900
    raw = d.rename(columns={"id": "vehicle_id", "center_easting": "x", "center_northing": "y"}).reset_index(drop=True)
    out = positions_per_second(raw)
    out = out[out["type"].isin(SCORED) & out["vehicle_id"].isin(drives)]
    group = out["vehicle_id"].map(quarter).astype(int).map("{:02d}".format)
    return out.assign(vid=out["vehicle_id"].astype(str), group=group, environment="urban", scenario="braunschweig",
                      speed_limit_kmh=LIMIT_KMH, density=out["density_50m"])
