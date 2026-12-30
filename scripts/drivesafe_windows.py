"""
Windows of 60 s ending every 10 s on the UAH trips, with the scores that the DriveSafe application gave at that moment.

    python scripts/drivesafe_windows.py

DriveSafe wrote its scores to SEMANTIC_ONLINE.txt. The first group of columns (4 to 14) equals the final score of the trip
in its last row and is the trip so far. The second group (15 to 26) recovers 60 s after an event and is the last minute.
Also estimates the limits that DriveSafe uses: the peak acceleration of the events that it recorded, and the limits of
speeding and of short headway whose share of time follows its scores best.

Writes data/clean/drivesafe_windows.csv.gz (UAH terms, not to be published) and results/drivesafe_limits.csv.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from datasets import uah  # noqa: E402
from paths import RECORDINGS_DIR, clean_table, result  # noqa: E402

WINDOW, STEP, SHARE_SEEN = 60, 10, 0.6
TRIP_SO_FAR, LAST_MINUTE = 13, 25            # columns of the aggressive share, counted from 0
EVENTS, LATERAL, LONGITUDINAL = {1: "brake", 2: "turn", 3: "acceleration"}, 6, 7


def windows(trips):
    d = pd.read_csv(clean_table("uah"))
    d = d[d["speed_kmh"] >= 5]
    rows = []
    for trip in trips:
        if trip["behavior"] == "drowsy":
            continue
        online = np.loadtxt(os.path.join(trip["path"], "SEMANTIC_ONLINE.txt"))
        t = np.sort(d.loc[d["vid"] == trip["trip"], "t"].to_numpy())
        for end in np.arange(WINDOW, online[-1, 0], STEP):
            if ((t > end - WINDOW) & (t <= end)).sum() < SHARE_SEEN * WINDOW:
                continue
            now = online[np.searchsorted(online[:, 0], end, side="right") - 1]      # the latest scores at that moment
            rows.append({"trip": trip["trip"], "driver": trip["driver"], "label": trip["behavior"], "end": end,
                         "drivesafe_trip_so_far": now[TRIP_SO_FAR], "drivesafe_last_minute": now[LAST_MINUTE]})
    return pd.DataFrame(rows)


def event_limits(trips):
    """lowest 5% and median of the peak acceleration (g) of the recorded events, per kind and level"""
    rows = []
    for trip in trips:
        path = os.path.join(trip["path"], "EVENTS_INERTIAL.txt")
        if not os.path.getsize(path):
            continue
        a = np.loadtxt(os.path.join(trip["path"], "RAW_ACCELEROMETERS.txt"))
        for time, kind, level in np.loadtxt(path, ndmin=2)[:, :3]:
            near = a[np.abs(a[:, 0] - time) <= 1]
            if len(near):
                peak = np.abs(near[:, LATERAL if kind == 2 else LONGITUDINAL]).max()
                rows.append((EVENTS[int(kind)], int(level), peak))
    g = pd.DataFrame(rows, columns=["event", "level", "peak"]).groupby(["event", "level"])["peak"]
    return [{"quantity": f"{e} level {k}, {name} of the peak (g)", "value": v} for name, s in
            (("lowest 5%", g.quantile(0.05)), ("median", g.median())) for (e, k), v in s.items()]


def score_limits(trips):
    """correlation of two DriveSafe scores with the share of time beyond each limit; the most negative one fits best"""
    rows = []
    for trip in trips:
        gps, road, ahead = (np.loadtxt(os.path.join(trip["path"], f), usecols=c) for f, c in
                            (("RAW_GPS.txt", (0, 1)), ("PROC_OPENSTREETMAP_DATA.txt", (0, 1)),
                             ("PROC_VEHICLE_DETECTION.txt", (0, 1, 2))))
        speed, limit = np.interp(road[:, 0], gps[:, 0], gps[:, 1]), road[:, 1]
        speed, limit = speed[limit > 0], limit[limit > 0]
        headway = np.where(ahead[:, 1] > 0, ahead[:, 2], np.inf)
        with open(os.path.join(trip["path"], "SEMANTIC_FINAL.txt")) as f:
            final = [float("".join(c for c in line if c in "0123456789.-")) for line in f.read().split("\n")[43:54]]
        rows.append({"speeding score": final[6], "following score": final[7],
                     **{f"speeding, {x}% over the limit": np.mean(speed > limit * (1 + x / 100)) for x in (0, 5, 10, 15, 20, 30)},
                     **{f"following, headway below {h} s": np.mean(headway < h) for h in (0.5, 0.8, 1.0, 1.2, 1.5, 2.0)}})
    d = pd.DataFrame(rows)
    return [{"quantity": f"correlation of the {c.split(',')[0]} score, {c.split(', ')[1]}",
             "value": np.corrcoef(d[c], d[c.split(",")[0] + " score"])[0, 1]} for c in d.columns[2:]]


def main():
    trips = uah.find_trips(os.path.join(RECORDINGS_DIR, "uah"))
    w = windows(trips)
    w.to_csv(clean_table("drivesafe_windows"), index=False)
    print(f"{len(w)} windows, {w['trip'].nunique()} trips")
    limits = pd.DataFrame(event_limits(trips) + score_limits(trips))
    limits.to_csv(result("drivesafe_limits.csv"), index=False, float_format="%.4f")
    print(limits.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
