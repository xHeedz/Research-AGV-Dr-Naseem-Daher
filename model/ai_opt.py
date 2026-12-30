"""
The optimised index AI_opt (Section III.C of the paper): a logistic regression on the four terms of the index over the last
60 s, a memory of the whole trip and four cues taken from the DriveSafe rules.

Every constant can be changed, which scripts/index_constants.py does one at a time.
"""
import numpy as np
import pandas as pd

from model.final_index import WEIGHTS
from model.statistics import cut_off_equal_errors, standardised_logistic
from paths import clean_table

INPUTS = ["speed", "acceleration", "closeness", "lane offset", "memory", "time over the limit", "time below 0.5 s headway",
          "hard brakes", "hard accelerations"]
CONSTANTS = {
    "speed scale": 150.0, "speed power": 2.0,                      # km/h
    "acceleration scale": 5.0, "acceleration power": 1.0,          # m/s2
    "gap scale": 50.0, "headway scale": 3.0, "alpha": 0.5,         # m, s, share of the metres
    "lane scale": 1.5,                                             # m
    "over the limit": 0.15, "short headway": 0.5,                  # share, s
    "hard brake": 0.19, "hard acceleration": 0.12,                 # g
    "memory": 300.0, "window": 60.0, "penalty": 1e-2,              # s, s, L2
}
G = 9.81                                                           # m/s2


def uah_windows():
    """windows of 60 s ending every 10 s with the DriveSafe scores (scripts/drivesafe_windows.py), and the trips"""
    windows = pd.read_csv(clean_table("drivesafe_windows"))
    d = pd.read_csv(clean_table("uah"))
    d = d[d["speed_kmh"] >= 5].sort_values(["vid", "t"])
    trips = {trip: {c: g[c].to_numpy(float) for c in ("t", "speed_kmh", "accel", "gap_m", "wave_m", "speed_limit_kmh")}
             for trip, g in d.groupby("vid")}
    return windows, trips


def terms(trip, c):
    """the four terms of every second, NaN where the signal is unknown"""
    v, a, gap, offset, limit = (trip[k] for k in ("speed_kmh", "accel", "gap_m", "wave_m", "speed_limit_kmh"))
    scale = np.where(limit > 0, limit, 120.0) * 1.25 if c["speed scale"] == "limit" else c["speed scale"]
    headway = gap / np.maximum(v / 3.6, 0.5)
    metres = np.where(gap <= c["gap scale"], np.maximum(1 - gap / c["gap scale"], 0) ** 2, 0.0)
    seconds = np.where(headway <= c["headway scale"], np.maximum(1 - headway / c["headway scale"], 0) ** 2, 0.0)
    return np.c_[np.minimum(v / scale, 1) ** c["speed power"],
                 np.minimum(np.abs(a) / c["acceleration scale"], 1) ** c["acceleration power"],
                 np.where(np.isnan(gap), np.nan, c["alpha"] * metres + (1 - c["alpha"]) * seconds),
                 np.minimum(np.abs(offset) / c["lane scale"], 1)]


def count(event, signal):
    """number of seconds with the event; seconds without the signal count like the average of the others"""
    known = ~np.isnan(signal)
    return event[known].mean() * len(event) if known.any() else np.nan


def inputs(windows, trips, c=CONSTANTS):
    """(windows, 9): means of the four terms, memory, shares over the limit and below the headway, brakes, accelerations"""
    out = np.full((len(windows), 9), np.nan)
    for name, rows in windows.groupby("trip"):
        trip = trips[name]
        t, v, a, limit = (trip[k] for k in ("t", "speed_kmh", "accel", "speed_limit_kmh"))
        x = terms(trip, c)
        known = ~np.isnan(x)
        x = np.where(known, x, 0.0)
        over = np.where(limit > 0, v > (1 + c["over the limit"]) * limit, np.nan).astype(float)
        headway = trip["gap_m"] / np.maximum(v / 3.6, 0.5)
        close = np.where(np.isnan(headway), 0.0, headway < c["short headway"])
        for i, end in zip(rows.index, rows["end"]):
            now, past = (t > end - c["window"]) & (t <= end), t <= end
            fade = np.exp(-(end - t[past]) / c["memory"])[:, None]
            weight = (known[past] * fade).sum(0)
            mean = np.where(weight > 0, (x[past] * fade).sum(0) / np.maximum(weight, 1e-9), 0)
            memory = 100 * (mean * WEIGHTS).sum() / max(((weight > 0) * WEIGHTS).sum(), 1e-9)
            n, o = known[now].sum(0), over[now][~np.isnan(over[now])]
            out[i] = np.r_[np.where(n > 0, x[now].sum(0) / np.maximum(n, 1), np.nan), memory, o.mean() if len(o) else np.nan,
                           close[now].mean(), count(a[now] < -c["hard brake"] * G, a[now]),
                           count(a[now] > c["hard acceleration"] * G, a[now])]
    return out


def plain_index(x):
    """the index of equation (4) from the means of the four terms"""
    known = ~np.isnan(x[:, :4])
    return 100 * (np.where(known, x[:, :4], 0) * WEIGHTS).sum(1) / (known * WEIGHTS).sum(1)


def held_out(x, aggressive, driver, penalty=CONSTANTS["penalty"], use=None):
    """
    Score and label of every window, each driver judged by a model and a cut off from the other drivers.

    x: a matrix is fitted by logistic regression, a vector is used as the score. use: rows that take part.
    """
    use = np.ones(len(aggressive), bool) if use is None else use
    score, label = np.full(len(aggressive), np.nan), np.zeros(len(aggressive), bool)
    x = np.nan_to_num(x)
    for d in np.unique(driver[use]):
        test, train = use & (driver == d), use & (driver != d)
        f = standardised_logistic(x[train], aggressive[train].astype(float), penalty) if x.ndim == 2 else (lambda z: z)
        score[test] = f(x[test])
        label[test] = score[test] > cut_off_equal_errors(f(x[train]), aggressive[train])
    return score, label
