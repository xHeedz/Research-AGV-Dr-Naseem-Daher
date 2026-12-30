"""
pNEUMA: drone recordings of the centre of Athens, 25 Hz (Barmpounakis and Geroliminis 2020, CC BY-NC 4.0).

One line per vehicle, separated by semicolons: track_id; type; traveled_d; avg_speed; then lat; lon; speed (km/h);
lon_acc; lat_acc; time (s) again and again.

The data hold neither lanes nor the vehicle ahead. The gap is therefore measured to the nearest vehicle ahead within 100 m
whose centre lies at most 1.6 m beside the own heading line and whose heading differs by at most 30 degrees. Motorcycles
can be the vehicle ahead but are not scored.
"""
import numpy as np
import pandas as pd

from datasets.past import acceleration

LENGTH_M = {"Car": 4.5, "Taxi": 4.5, "Medium Vehicle": 6.5, "Heavy Vehicle": 10.0, "Bus": 12.0, "Motorcycle": 2.0}
SCORED = ("Car", "Taxi", "Medium Vehicle", "Heavy Vehicle", "Bus")
EARTH_R = 6371000.0


def read_raw(path):
    """one row per vehicle and frame, positions in metres"""
    rows = []
    with open(path) as f:
        next(f)
        for line in f:
            p = [x.strip() for x in line.strip().strip(";").split(";")]
            if len(p) < 10:
                continue
            vid, typ = int(p[0]), p[1]
            a = np.array(p[4:4 + (len(p) - 4) // 6 * 6], dtype=float).reshape(-1, 6)
            rows.append(pd.DataFrame({"vehicle_id": vid, "type": typ, "lat": a[:, 0], "lon": a[:, 1],
                                      "speed_kmh": a[:, 2], "lon_acc": a[:, 3], "lat_acc": a[:, 4], "t": a[:, 5]}))
    d = pd.concat(rows, ignore_index=True)
    lat0, lon0 = d["lat"].mean(), d["lon"].mean()
    d["x"] = np.deg2rad(d["lon"] - lon0) * EARTH_R * np.cos(np.deg2rad(lat0))
    d["y"] = np.deg2rad(d["lat"] - lat0) * EARTH_R
    return d


def per_second(raw, cone_lat_m=1.6, heading_tol_deg=30.0, lookahead_m=100.0, density_r_m=50.0):
    """
    One row per vehicle and second, with the number of vehicles within 50 m.

    The heading is the direction of the last movement of more than 0.25 m in a second. Before it, the gap is unknown and
    the vehicle does not count as ahead of others. An optional column `moved` (the vehicle has driven so far) leaves
    out parked vehicles.
    """
    d = raw[np.isclose(raw["t"] % 1.0, 0.0, atol=0.021) | np.isclose(raw["t"] % 1.0, 1.0, atol=0.021)].copy()
    d["t"] = np.round(d["t"])
    d = d.drop_duplicates(["vehicle_id", "t"]).sort_values(["vehicle_id", "t"])
    g = d.groupby("vehicle_id", sort=False)
    accel, time, speed = np.full(len(d), np.nan), d["t"].to_numpy(), d["speed_kmh"].to_numpy(float) / 3.6
    for ix in g.indices.values():
        accel[ix] = acceleration(speed[ix], time[ix])
    d["accel"] = accel
    dx, dy = g["x"].diff(), g["y"].diff()
    moved = d["moved"].to_numpy(bool) if "moved" in d else np.ones(len(d), bool)
    heading = np.arctan2(dy, dx).where((np.hypot(dx, dy) > 0.25) & moved)
    d["heading"], d["moved"] = heading.groupby(d["vehicle_id"]).ffill(), moved
    d["length"] = d["type"].map(LENGTH_M).fillna(4.5)

    gap = np.full(len(d), np.nan)
    dens = np.zeros(len(d))
    idx = np.arange(len(d))
    for _, rows in d.groupby("t").indices.items():
        sub = d.iloc[rows]
        x, y, h, L = (sub[c].to_numpy() for c in ("x", "y", "heading", "length"))
        ok = np.isfinite(h)
        DX, DY = x[None, :] - x[:, None], y[None, :] - y[:, None]
        lon = DX * np.cos(h)[:, None] + DY * np.sin(h)[:, None]
        lat = -DX * np.sin(h)[:, None] + DY * np.cos(h)[:, None]
        dh = np.abs((h[None, :] - h[:, None] + np.pi) % (2 * np.pi) - np.pi)
        cand = (lon > 0) & (lon <= lookahead_m) & (np.abs(lat) <= cone_lat_m) & (dh <= np.deg2rad(heading_tol_deg))
        cand &= ok[:, None] & ok[None, :]
        lon_c = np.where(cand, lon, np.inf)
        j = lon_c.argmin(axis=1)
        has = np.isfinite(lon_c[np.arange(len(sub)), j])
        bumper = lon_c[np.arange(len(sub)), j] - (L + L[j]) / 2
        gap[idx[rows]] = np.where(ok, np.where(has, np.clip(bumper, 0.1, None), 0.0), np.nan)
        near = (np.hypot(DX, DY) <= density_r_m) & sub["moved"].to_numpy()[None, :]
        np.fill_diagonal(near, False)
        dens[idx[rows]] = near.sum(axis=1)
    d["gap_m"] = gap
    d["density_50m"] = dens
    out = pd.DataFrame({"t": d["t"], "vehicle_id": d["vehicle_id"], "type": d["type"], "speed_kmh": d["speed_kmh"],
                        "accel": d["accel"], "gap_m": d["gap_m"], "wave_m": 0.0, "density_50m": d["density_50m"],
                        "label": "unlabelled"})
    return out.reset_index(drop=True)
