"""
Cleaning rules shared by all sources. Unknown values become NaN and are later left out, never counted as 0.

    1  acceleration above 8 m/s2: the row is dropped
    2  lane offset unknown: no lanes in the source, lane not detected, or more than 2 m
    3  gap impossible above 20 km/h (below 2 m or 0.3 s): unknown
    4  gap 0 means that no vehicle is ahead, except for the phone camera of UAH, where it is unknown

Adds the column leader: 1 a vehicle is ahead, 0 none, NaN unknown.
"""
import numpy as np
import pandas as pd

NO_LANES = {"pneuma", "inD", "rounD"}
CAMERA_GAP = {"uah"}
ACCEL_MAX = 8.0
WAVE_MAX = 2.0
GAP_MIN_M, THW_MIN_S, MOVING_KMH = 2.0, 0.3, 20.0


def clean(ps, source):
    """returns the cleaned table and the number of rows changed by every rule"""
    d = ps.copy()
    log = {"source": source, "rows_in": len(d)}
    bad_a = (d["accel"].abs() > ACCEL_MAX) | np.isclose(d["accel"].abs(), 9.0)
    log["rule1_accel_dropped"] = int(bad_a.sum())
    d = d[~bad_a].copy()

    wave = d["wave_m"].astype(float)
    if source in NO_LANES:
        unknown_w = pd.Series(True, index=d.index)
    else:
        unknown_w = wave.isna() | (wave > WAVE_MAX)
        if "lane_valid" in d:
            unknown_w |= ~d["lane_valid"].astype(bool)
    log["rule2_wave_unknown"] = int(unknown_w.sum())
    d["wave_m"] = wave.mask(unknown_w)

    gap = d["gap_m"].astype(float)
    v = d["speed_kmh"] / 3.6
    moving = d["speed_kmh"] > MOVING_KMH
    impossible = (gap > 0) & moving & ((gap < GAP_MIN_M) | (gap / v.clip(lower=0.5) < THW_MIN_S))
    log["rule3_gap_impossible"] = int(impossible.sum())
    leader = pd.Series(np.where(gap > 0, 1.0, 0.0), index=d.index).mask(gap.isna())
    if source in CAMERA_GAP:
        not_seen = gap <= 0
        log["rule4_gap_not_detected"] = int(not_seen.sum())
        leader = leader.mask(not_seen)
        gap = gap.mask(not_seen)
    else:
        log["rule4_gap_not_detected"] = 0
    gap = gap.mask(impossible)
    leader = leader.mask(impossible)
    d["gap_m"] = gap
    d["leader"] = leader
    log["rows_out"] = len(d)
    return d, log
