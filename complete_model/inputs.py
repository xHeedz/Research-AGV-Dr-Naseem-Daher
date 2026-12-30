"""
The 22 inputs of the complete model (Table III of the paper), computed after every watched second.

The inputs after n seconds come from the first n rows of the vehicle and never from a later one (tests/test_past_only.py).
The table given to `watch` holds one row per vehicle and second with the columns vid, t, speed_kmh, accel, gap_m, wave_m,
leader, traffic_kmh, speed_limit_kmh and environment. A gap of 0 means that no vehicle is ahead, a missing gap that it is
unknown.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from datasets.signals import add_signals, danger_per_second
from model.final_index import ALPHA, WEIGHTS, closeness

G = 9.81                                     # m/s2
INPUTS = [
    "speed", "acceleration", "closeness", "lane offset",                                   # index
    "speed above the traffic", "following time below 1 s", "a90",                          # transfer model
    "memory of 5 min", "time 15% over the limit", "time below 0.5 s", "hard brakes", "hard accelerations",   # AI_opt
    "all time below 1 s", "memory of 10 s", "mean danger",                                 # new
    "headway", "inverse headway", "gap", "change of headway",                              # present moment
    "predicted short headway", "headway to nearest vehicle", "relative speed of nearest vehicle",   # vehicle ahead
]
INDEX = [INPUTS.index(k) for k in ("speed", "acceleration", "closeness", "lane offset")]
TRANSFER = INDEX + [INPUTS.index(k) for k in ("speed above the traffic", "following time below 1 s", "a90")]
AI_OPT = INDEX + [INPUTS.index(k) for k in ("memory of 5 min", "time 15% over the limit", "time below 0.5 s",
                                            "hard brakes", "hard accelerations")]
COMPLETE = list(range(len(INPUTS)))
AGENT_STATE = COMPLETE[:19]                  # inputs of the model read in training the agent


@dataclass
class Watched:
    """one entry per vehicle; the second axis is the number of watched seconds minus one"""
    vid: np.ndarray
    seconds: np.ndarray                      # seconds available, at most the length of the second axis
    inputs: np.ndarray                       # (vehicles, seconds, 22)
    danger: np.ndarray                       # (vehicles, seconds), equation (9)
    highway: np.ndarray                      # 1 on highways, 0 elsewhere


def _running_mean(x):
    """mean of the known values so far, along the seconds; NaN while nothing is known"""
    known = ~np.isnan(x)
    total, count = np.where(known, x, 0).cumsum(1), known.cumsum(1)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def _memory(terms, tau):
    """index of means whose past seconds fade by exp(-1 / tau) per second"""
    known = ~np.isnan(terms)
    fade = np.exp(np.arange(terms.shape[1]) / tau)[None, :, None]
    total, weight = (np.where(known, terms, 0) * fade).cumsum(1), (known * fade).cumsum(1)
    seen = weight > 1e-9
    mean = np.where(seen, total / np.maximum(weight, 1e-9), 0)
    return (mean * WEIGHTS).sum(2) / np.maximum((seen * WEIGHTS).sum(2), 1e-9)


def _relative_speed(gap, row, t):
    """speed of the recorded vehicle ahead minus the own speed (m/s), from the change of the gap; 0 when unknown"""
    out = np.full(len(gap), np.nan)
    for back in (1, 2):                      # over two seconds where possible, otherwise over one
        change = np.full(len(gap), np.nan)
        change[back:] = (gap[back:] - gap[:-back]) / back
        same = np.r_[np.zeros(back, bool), (row[back:] == row[:-back]) & (np.abs(t[back:] - t[:-back] - back) < 0.3)]
        change = np.where(same & (np.abs(change) < 12), change, np.nan)       # a larger jump: another vehicle
        out = np.where(np.isnan(change), out, change)
    return np.nan_to_num(out)


def watch(table, longest=120, nearest=None):
    """
    Inputs of every vehicle after each of its first `longest` seconds.

    nearest: optional table with the three inputs of the vehicle ahead measured from the positions of all vehicles
    (complete_model/vehicle_ahead.py), used at roundabouts and in Delhi and Noida.
    """
    d = add_signals(table.sort_values(["vid", "t"]))
    d["danger"] = danger_per_second(d)
    k = d.groupby("vid").cumcount()
    d, k = d[k < longest], k[k < longest].to_numpy()
    vid, row = np.unique(d["vid"].to_numpy().astype(str), return_inverse=True)
    seconds = np.bincount(row)
    shape = (len(vid), longest)

    def grid(x, fill=np.nan):
        out = np.full(shape, fill, float)
        out[row, k] = x
        return out

    v = d["speed_kmh"].to_numpy(float) / 3.6
    gap, accel = d["gap_m"].to_numpy(float), d["accel"].to_numpy(float)
    limit, traffic = d["speed_limit_kmh"].to_numpy(float), d["traffic_kmh"].to_numpy(float)
    ahead = gap > 0
    headway = np.where(ahead, gap / v, np.nan)
    alpha = d["environment"].map(ALPHA).fillna(0.5).to_numpy()

    terms = np.dstack([grid(np.minimum(v * 3.6 / 150, 1) ** 2),
                       grid(np.minimum(np.abs(accel) / 5, 1)),
                       grid(np.where(np.isnan(gap), np.nan, closeness(np.where(ahead, gap, 1e9), v, alpha))),
                       grid(np.minimum(np.abs(d["wave_m"].to_numpy(float)) / 1.5, 1))])
    means = _running_mean(np.dstack([
        terms,
        grid(np.clip((v * 3.6 - traffic) / np.maximum(traffic, 10), 0, 1)),
        grid(np.where(headway < 3, (headway < 1) * 1.0, np.nan)),
        grid(np.where(limit > 0, (v * 3.6 > 1.15 * limit) * 1.0, np.nan)),
        grid((headway < 0.5) * 1.0),
        grid(np.where(np.isnan(accel), np.nan, 60.0 * (accel < -0.19 * G))),
        grid(np.where(np.isnan(accel), np.nan, 60.0 * (accel > 0.12 * G))),
    ]))
    means[..., 5] = np.nan_to_num(means[..., 5])
    size, a90 = grid(np.abs(accel)), np.full(shape, np.nan)
    danger = grid(d["danger"], 0.0)
    count = np.arange(1, longest + 1)
    for n in count:
        seen = seconds >= n
        seen &= ~np.isnan(size[:, :n]).all(1)
        a90[seen, n - 1] = np.nanquantile(size[seen, :n], 0.9, axis=1)
    short = grid((np.where(ahead, gap / v, np.inf) < 1) * 1.0, 0.0).cumsum(1) / count

    now = grid(np.where(ahead, np.minimum(np.where(ahead, gap, 1) / v, 6), 6.0))
    before = np.concatenate([np.repeat(now[:, :1], min(3, longest), 1), now[:, :-3]], 1)[:, :longest]
    present = np.dstack([now, 1 / np.maximum(now, 0.3), grid(np.where(ahead, np.minimum(gap, 100), 100)), now - before])

    if nearest is None:
        slow = np.maximum(v, 0.5)
        relative = _relative_speed(np.where(ahead, gap, np.nan), row, d["t"].to_numpy(float))
        future = [np.where(ahead, np.maximum(np.where(ahead, gap, 0) + relative * s, 0.1), 1e9) / slow < 0.9
                  for s in range(1, 6)]
        vehicle_ahead = np.dstack([grid(np.mean(future, 0), 0.0),
                                   grid(np.where(ahead, np.minimum(np.where(ahead, gap, 1) / slow, 8), 8.0), 0.0),
                                   grid(relative, 0.0)])
    else:
        joined = pd.DataFrame({"vid": d["vid"].to_numpy().astype(str), "k": k}).merge(nearest, on=["vid", "k"], how="left")
        if joined.isna().to_numpy().any():
            raise ValueError("the table of the nearest vehicles does not cover every watched second")
        vehicle_ahead = np.dstack([grid(joined[c], 0.0) for c in ("short_share", "headway", "relative_speed")])

    inputs = np.dstack([means[..., :6], a90, _memory(terms, 300.0), means[..., 6:10], short, _memory(terms, 10.0),
                        danger.cumsum(1) / count, present, vehicle_ahead]).astype(np.float32)
    highway = (d.groupby(row)["environment"].first() == "highway").to_numpy() * 1.0
    return Watched(vid, seconds, inputs, danger.astype(np.float32), highway)


def relative(inputs, seconds, place, reference, least=50):
    """
    Every input as its distance from the local median in units of the local interquartile range, after each second.

    place: the group a vehicle is compared with (road, and vehicle class in India). reference: the vehicles that give
    the median and the range, never those that are tested; no label is needed. With fewer than `least` reference
    vehicles still in view, the last median and range are kept. Without any the input stays 0.
    """
    out = np.zeros_like(inputs)
    for p in np.unique(place):
        here, median, spread = place == p, None, None
        for n in range(inputs.shape[1]):
            seen = here & (seconds > n)
            ref = seen & reference
            if not seen.any() or (median is None and not ref.any()):
                break
            if median is None or ref.sum() >= least:
                x = inputs[ref, n]
                median = np.nanmedian(x, 0)
                low, high = np.nanpercentile(x, [25, 75], axis=0)
                spread = np.where(high > low, high - low, np.nanstd(x, 0))
            with np.errstate(all="ignore"):
                z = (inputs[seen, n] - median) / np.where(spread > 0, spread, np.nan)
            out[seen, n] = np.clip(np.nan_to_num(z, nan=0, posinf=0, neginf=0), -10, 10)
    return out
