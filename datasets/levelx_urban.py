"""
inD (intersections) and rounD (roundabouts): drone recordings in Germany, 25 Hz, levelXdata.

Files of recording XX: XX_recordingMeta.csv, XX_tracksMeta.csv and XX_tracks.csv. They hold neither the vehicle ahead nor
the lanes, so the gap is measured from the positions as in pNEUMA (datasets/pneuma.py) and the lane offset is unknown.
Pedestrians are left out. Bicycles and motorcycles can be the vehicle ahead but are not scored. Parked vehicles, slower
than 2 km/h on their whole track, are removed.
"""
import glob
import os

import numpy as np
import pandas as pd

from datasets.pneuma import per_second as positions_per_second

TYPE = {"car": "Car", "van": "Medium Vehicle", "truck_bus": "Heavy Vehicle", "truck": "Heavy Vehicle",
        "bus": "Bus", "trailer": "Heavy Vehicle", "motorcycle": "Motorcycle", "bicycle": "Bicycle"}
SCORED = ("Car", "Medium Vehicle", "Heavy Vehicle", "Bus")
PARKED_KMH = 2.0


def recordings(root):
    return sorted(os.path.basename(p)[:2] for p in glob.glob(os.path.join(root, "*_tracks.csv")))


def _whole_seconds(root, rec):
    """recording description and one row per moving road user and second"""
    meta = pd.read_csv(os.path.join(root, f"{rec}_recordingMeta.csv")).iloc[0]
    rate = int(round(float(meta["frameRate"])))
    kinds = pd.read_csv(os.path.join(root, f"{rec}_tracksMeta.csv"), usecols=["trackId", "class"])
    kinds = kinds[kinds["class"].isin(TYPE)]
    d = pd.read_csv(os.path.join(root, f"{rec}_tracks.csv"),
                    usecols=["frame", "trackId", "xCenter", "yCenter", "heading", "xVelocity", "yVelocity"])
    d = d[(d["frame"] % rate == 0) & d["trackId"].isin(kinds["trackId"])].merge(kinds, on="trackId")
    d["t"], d["speed_kmh"] = d["frame"] / rate, np.hypot(d["xVelocity"], d["yVelocity"]) * 3.6
    return meta, d[d.groupby("trackId")["speed_kmh"].transform("max") >= PARKED_KMH]


def per_second(root, rec):
    meta, d = _whole_seconds(root, rec)
    if not len(d):
        return pd.DataFrame()
    raw = pd.DataFrame({"vehicle_id": d["trackId"].to_numpy(), "type": d["class"].map(TYPE).to_numpy(),
                        "t": d["t"].to_numpy(), "x": d["xCenter"].to_numpy(), "y": d["yCenter"].to_numpy(),
                        "speed_kmh": d["speed_kmh"].to_numpy()})
    out = positions_per_second(raw)
    out = out[out["type"].isin(SCORED)].copy()
    limit = float(meta["speedLimit"])
    out["vehicle_id"] = rec + "_" + out["vehicle_id"].astype(str)
    out["recording"] = rec
    out["speed_limit_kmh"] = limit * 3.6 if limit > 0 else np.nan
    return out.reset_index(drop=True)


def positions(root, rec):
    """positions of all road users for complete_model/vehicle_ahead.py"""
    d = _whole_seconds(root, rec)[1]
    return pd.DataFrame({"vid": rec + "_" + d["trackId"].astype(str), "t": d["t"], "x": d["xCenter"], "y": d["yCenter"],
                         "heading": np.radians(d["heading"]), "kind": d["class"]})
