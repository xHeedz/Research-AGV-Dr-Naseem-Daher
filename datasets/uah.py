"""
UAH DriveSet (Romera, Bergasa and Arroyo, ITSC 2016): six drivers on a motorway and a secondary road, recorded by a phone.

Every trip has a folder such as D1/20151110175712-16km-D1-NORMAL1-SECONDARY. Files are separated by blanks, the first
column is the time in seconds:

    RAW_GPS                 1 speed (km/h)
    PROC_LANE_DETECTION     1 distance from the lane centre (m), 3 road width (m), 4 state (2: lanes detected)
    PROC_VEHICLE_DETECTION  1 distance to the vehicle ahead (m, negative when none is seen)
"""
import os
import re

import numpy as np
import pandas as pd

ROAD_TO_ENV = {"motorway": "highway", "secondary": "urban"}
LANE_DETECTED = 2

TRIP_RE = re.compile(r"(?P<date>\d{14})-(?:(?P<km>[\d.]+)km-)?(?P<driver>D\d+)-"
                     r"(?P<behavior>NORMAL\d?|AGGRESSIVE|DROWSY)-(?P<road>MOTORWAY|SECONDARY)", re.I)


def find_trips(root):
    trips = []
    for dirpath, dirnames, _ in os.walk(root):
        for d in dirnames:
            m = TRIP_RE.search(d)
            if m:
                trips.append({
                    "path": os.path.join(dirpath, d),
                    "trip": d,
                    "driver": m.group("driver").upper(),
                    "behavior": re.sub(r"\d", "", m.group("behavior").lower()),
                    "road": m.group("road").lower(),
                    "environment": ROAD_TO_ENV[m.group("road").lower()],
                })
    if not trips:
        raise FileNotFoundError(f"no UAH DriveSet trip folders found under {root}")
    return sorted(trips, key=lambda t: (t["driver"], t["road"], t["behavior"], t["trip"]))


def _read(path):
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    return df if len(df) else None


def load_trip(trip):
    """one row per second: speed smoothed over 3 s, its derivative, distance to the vehicle ahead and lane offset"""
    gps = _read(os.path.join(trip["path"], "RAW_GPS.txt"))
    if gps is None or gps.shape[1] < 2:
        raise ValueError(f"RAW_GPS.txt missing or malformed in {trip['path']}")
    gps = gps[[0, 1]].rename(columns={0: "t", 1: "speed_kmh"}).sort_values("t").drop_duplicates("t")
    gps = gps[(gps["speed_kmh"] >= 0) & (gps["speed_kmh"] < 250)]
    t = gps["t"].to_numpy(float)
    v = pd.Series(gps["speed_kmh"].to_numpy(float) / 3.6).rolling(3, center=True, min_periods=1).mean().to_numpy()
    accel = np.gradient(v, t) if len(t) > 2 else np.zeros_like(v)
    accel = np.clip(accel, -9.0, 9.0)

    out = pd.DataFrame({"t": t, "speed_kmh": v * 3.6, "accel": accel, "gap_m": 0.0, "wave_m": 0.0,
                        "lane_valid": False})

    lane = _read(os.path.join(trip["path"], "PROC_LANE_DETECTION.txt"))
    if lane is not None and lane.shape[1] >= 4:
        ok = lane[(lane[3] > 0) & (lane[1].abs() <= 2.0)]
        if lane.shape[1] >= 5:
            ok = ok[ok[4] == LANE_DETECTED]
        if len(ok):
            idx = np.searchsorted(ok[0].to_numpy(), t).clip(0, len(ok) - 1)
            near = np.abs(ok[0].to_numpy()[idx] - t) <= 1.0
            out.loc[near, "wave_m"] = np.abs(ok[1].to_numpy()[idx][near])
            out.loc[near, "lane_valid"] = True

    veh = _read(os.path.join(trip["path"], "PROC_VEHICLE_DETECTION.txt"))
    if veh is not None and veh.shape[1] >= 2:
        vt, vd = veh[0].to_numpy(float), veh[1].to_numpy(float)
        idx = np.searchsorted(vt, t).clip(0, len(vt) - 1)
        near = np.abs(vt[idx] - t) <= 1.5
        out.loc[near, "gap_m"] = np.where(vd[idx][near] > 0, vd[idx][near], 0.0)
    return out
