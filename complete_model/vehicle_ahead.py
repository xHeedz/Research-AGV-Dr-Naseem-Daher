"""
The three inputs of the vehicle ahead where vehicles do not keep to lanes: roundabouts (rounD), Delhi and Noida.

They are measured from the positions of all vehicles, one table per recording with the columns
    vid, t, x, y, heading, kind          (metres, radians; kind: class of the road user, missing where unknown)

    short_share      share of the next 5 s, looked at once per second, in which the headway would be below 0.9 s if every
                     vehicle kept its speed and, at roundabouts, its turning rate
    headway          headway now to the nearest vehicle ahead, searched up to 2.6 m to either side, cut at 8 s
    relative_speed   speed of that vehicle minus the own speed (m/s), 0 without one

Speeds come from the position one second earlier, so no second after the current one is used. The predicted headway
counts a vehicle as ahead when it is within 1.6 m to either side (rounD) or when the two bodies overlap sideways
(Delhi and Noida, where the road axis is the x axis). Vehicles whose heading differs by 35 degrees or more are ignored.
Vehicles of unknown class are given the size of a car.
"""
import numpy as np
import pandas as pd

LENGTH = {"Car": 4.2, "Motorcycle": 2.0, "Tuk-Tuk": 3.0, "Medium Vehicle": 5.5, "Bus": 11.0, "Heavy Vehicle": 10.0,
          "car": 4.6, "van": 5.5, "truck": 10.0, "truck_bus": 10.0, "bus": 12.0, "trailer": 8.0, "motorcycle": 2.2,
          "bicycle": 1.8}
WIDTH = {"Car": 1.8, "Motorcycle": 0.8, "Tuk-Tuk": 1.4, "Medium Vehicle": 2.0, "Bus": 2.5, "Heavy Vehicle": 2.5}
SIDE, SIDE_PREDICTED, HEADING = 2.6, 1.6, np.radians(35)
SHORT_S, LONGEST_S, HORIZON_S = 0.9, 8.0, 5


def _turn(a):
    """angle between -pi and pi"""
    return (a + np.pi) % (2 * np.pi) - np.pi


def _motion(p):
    """velocity and turning rate of every vehicle from its previous row"""
    p = p.sort_values(["vid", "t"]).copy()
    before = p.groupby("vid")[["x", "y", "t", "heading"]].shift(1)
    dt = p["t"] - before["t"]
    p["vx"], p["vy"] = ((p["x"] - before["x"]) / dt).fillna(0), ((p["y"] - before["y"]) / dt).fillna(0)
    p["turn"] = (_turn(p["heading"] - before["heading"]) / dt).fillna(0).clip(-0.6, 0.6)
    return p


def _gaps(dx, dy, axis, heading, length, reach):
    """gap (m) from each vehicle (row) to every vehicle ahead of it (column), inf for all others; reach: sideways limit"""
    c, s = np.cos(axis)[:, None], np.sin(axis)[:, None]
    along, across = dx * c + dy * s, -dx * s + dy * c
    ahead = (np.abs(_turn(heading[None] - heading[:, None])) < HEADING) & (along > 0) & (np.abs(across) < reach)
    np.fill_diagonal(ahead, False)
    return np.where(ahead, along - (length[None] + length[:, None]) / 2, np.inf)


def inputs_from_positions(positions, watched, roundabout):
    """
    positions: table of one recording (module text); watched: table vid, t, k, speed_kmh of the seconds to score.
    Returns vid, k, short_share, headway, relative_speed.
    """
    p = _motion(positions)
    p = p.merge(watched[["vid", "t", "k", "speed_kmh"]], on=["vid", "t"], how="left")
    kind = p["kind"].fillna("car" if roundabout else "Car")
    p["length"], p["width"] = kind.map(LENGTH).fillna(4.5), kind.map(WIDTH).fillna(1.8)
    rows = []
    for _, z in p.groupby("t"):
        scored = z["k"].notna().to_numpy()
        if not scored.any():
            continue
        x, y, vx, vy, turn, length, width = (z[c].to_numpy(float) for c in
                                             ("x", "y", "vx", "vy", "turn", "length", "width"))
        seen = np.hypot(vx, vy)
        heading = z["heading"].to_numpy(float)
        if not roundabout:
            heading, turn = np.where(seen > 0.5, np.arctan2(vy, vx), heading), np.zeros(len(x))
        own = np.maximum(np.where(scored, z["speed_kmh"].to_numpy(float) / 3.6, seen), 0.5)     # as in the index
        reach = SIDE_PREDICTED if roundabout else (width[None] + width[:, None]) / 2
        axis = heading if roundabout else np.where(np.cos(heading) > 0, 0.0, np.pi)
        gaps = _gaps(x[None] - x[:, None], y[None] - y[:, None], axis, heading, length, SIDE)
        j = gaps.argmin(1)
        gap = gaps[np.arange(len(x)), j]
        found = np.isfinite(gap)
        headway = np.minimum(np.maximum(gap, 0.1) / own, LONGEST_S)
        relative = np.where(found, seen[j] - own, 0.0)
        # the own path is moved on with the own speed of the table, the paths of the others with the speed from their positions
        short = np.zeros(len(x))
        step, mine = np.zeros((len(x), 2)), np.zeros((len(x), 2))
        for s in range(1, HORIZON_S + 1):
            mid = heading + turn * (s - 0.5)
            unit = np.c_[np.cos(mid), np.sin(mid)]
            step, mine = step + seen[:, None] * unit, mine + own[:, None] * unit
            later = heading + turn * s
            dx = (x + step[:, 0])[None] - (x + mine[:, 0])[:, None]
            dy = (y + step[:, 1])[None] - (y + mine[:, 1])[:, None]
            gap = _gaps(dx, dy, later if roundabout else axis, later, length, reach).min(1)
            short += np.minimum(np.maximum(gap, 0.1) / own, LONGEST_S) < SHORT_S
        rows.append(pd.DataFrame({"vid": z["vid"].to_numpy(), "k": z["k"].to_numpy(), "short_share": short / HORIZON_S,
                                  "headway": headway, "relative_speed": relative})[scored])
    out = pd.concat(rows, ignore_index=True)
    return out.assign(k=out["k"].astype(int))
