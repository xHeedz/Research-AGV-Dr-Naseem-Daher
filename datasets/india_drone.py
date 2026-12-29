"""
Drone trajectories of the IIT Delhi group (Ali et al., arXiv 2512.11898, doi 10.5281/zenodo.17745347, CC BY 4.0): road
sections of 170 to 200 m between junctions in Delhi (DEL_4, DEL_5) and Noida (NDA_1, NDA_2), 10 Hz, mixed traffic that
does not keep to lanes.

- The road axis is the first principal axis of all positions. The direction of a vehicle is the sign of its mean speed
  along this axis.
- Gap: bumper to bumper to the nearest vehicle ahead in the same direction whose body overlaps sideways. 0 when none is
  within 100 m, unknown when none is seen and the end of the recorded section is less than 60 m ahead.
- The lane offset is unknown. The speed limit is 50 km/h.
- Pedestrians are left out. Bicycles, buses and commercial vehicles can be the vehicle ahead but are not scored.
"""
import numpy as np
import pandas as pd

LIMIT_KMH = 50.0
SCORED = {"Car": "car", "Motorcycle": "moto", "Tuk-Tuk": "auto"}
# width and length (m) by class, for the files without vehicle sizes (DEL_4, DEL_5)
SIZE = {"Car": (1.8, 4.2), "Motorcycle": (0.8, 2.0), "Tuk-Tuk": (1.4, 3.0), "Medium Vehicle": (2.0, 5.5),
        "Bus": (2.5, 11.0), "Heavy Vehicle": (2.5, 10.0)}


def read(path):
    with open(path, encoding="utf-8", errors="ignore") as f:
        separator = ";" if ";" in f.readline() else ","
    d = pd.read_csv(path, sep=separator, skipinitialspace=True, on_bad_lines="skip", low_memory=False)
    d.columns = [c.strip() for c in d.columns]
    d = d.rename(columns={"Track ID": "tid", "Type": "type", "Track Width [m]": "width", "Track Length [m]": "length",
                          "x [m]": "x", "y [m]": "y", "Speed [km/h]": "speed", "Time [s]": "time"})
    d["type"] = d["type"].astype(str).str.strip()
    d = d[d["type"] != "Pedestrian"]
    for c, k in (("width", 0), ("length", 1)):
        if c not in d:
            d[c] = d["type"].map({t: v[k] for t, v in SIZE.items()}).fillna((1.8, 4.2)[k])
    for c in ("width", "length", "x", "y", "speed", "time"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d.dropna(subset=["tid", "x", "y", "speed", "time"])


def _on_road_axis(path):
    """one row per road user and second with s (along the road), d (across it) and the direction of travel"""
    d = read(path)
    xy = d[["x", "y"]].to_numpy(float)
    centre = xy.mean(0)
    axis = np.linalg.svd(xy - centre, full_matrices=False)[2][0]
    d["s"] = (xy - centre) @ axis
    d["d"] = (xy - centre) @ np.array([-axis[1], axis[0]])
    d["sec"] = np.round(d["time"]).astype(int)
    d = d.loc[(d["time"] - d["sec"]).abs().groupby([d["tid"], d["sec"]]).idxmin()].sort_values(["tid", "sec"])
    d["direction"] = np.sign(d.groupby("tid")["s"].transform(lambda x: x.diff().mean())).fillna(1.0)
    return d


def _vehicle_id(group, d):
    return group + "/" + d["tid"].astype(int).astype(str)


def positions(path, group):
    """positions of all road users for complete_model/vehicle_ahead.py; the road axis is the x axis"""
    d = _on_road_axis(path)
    return pd.DataFrame({"vid": _vehicle_id(group, d), "t": d["sec"].astype(float), "x": d["s"], "y": d["d"],
                         "heading": np.where(d["direction"] > 0, 0.0, np.pi), "kind": d["type"]})


def per_second(path, group):
    d = _on_road_axis(path)
    d["along"] = d["s"] * d["direction"]
    d["end"] = d.groupby("direction")["along"].transform("max")
    d["speed_kmh"] = d.groupby("tid")["speed"].transform(lambda x: x.rolling(3, center=True, min_periods=1).mean())
    accel, start = np.zeros(len(d)), 0
    for _, g in d.groupby("tid", sort=False):
        n = len(g)
        if n > 2:
            accel[start:start + n] = np.clip(np.gradient(g["speed_kmh"].to_numpy() / 3.6, g["sec"].to_numpy(float)), -9, 9)
        start += n
    gaps, traffic = np.full(len(d), np.nan), np.full(len(d), np.nan)
    row = {k: i for i, k in enumerate(d.index)}
    for _, g in d.groupby(["sec", "direction"]):
        along, across, width, length, speed = (g[k].to_numpy(float) for k in ("along", "d", "width", "length", "speed_kmh"))
        n = len(g)
        others = (speed.sum() - speed) / (n - 1) if n > 1 else np.full(n, np.nan)
        for i in range(n):
            ahead = (along > along[i]) & (np.abs(across - across[i]) < (width + width[i]) / 2)
            ahead[i] = False
            if ahead.any():
                j = np.where(ahead)[0][np.argmin(along[ahead])]
                gap = along[j] - along[i] - (length[j] + length[i]) / 2
                gap = max(gap, 0.1) if gap <= 100 else 0.0
            else:
                gap = np.nan if g["end"].iloc[i] - along[i] < 60 else 0.0
            gaps[row[g.index[i]]], traffic[row[g.index[i]]] = gap, others[i]
    out = pd.DataFrame({"vid": _vehicle_id(group, d), "group": group, "t": d["sec"].astype(float),
                        "speed_kmh": d["speed_kmh"], "accel": accel, "gap_m": gaps, "wave_m": np.nan,
                        "leader": (np.nan_to_num(gaps) > 0).astype(float), "traffic_kmh": traffic,
                        "speed_limit_kmh": LIMIT_KMH, "vclass": d["type"].map(SCORED).fillna("other"),
                        "direction": d["direction"], "environment": "urban", "scenario": "india_real", "label": np.nan,
                        "source": "india_drone"})
    return out.reset_index(drop=True)
