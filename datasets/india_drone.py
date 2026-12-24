"""
IIT Delhi drone trajectories (Ali, Rao, Bhaskar and Chatterjee, arXiv 2512.11898; Zenodo 10.5281/zenodo.17745347,
CC BY 4.0): urban mid-block sections in Delhi (DEL_4, DEL_5) and Noida (NDA_1, NDA_2), heterogeneous traffic without
lane discipline, positions at 10 Hz over a stretch of 170 to 200 m.

Reduced to the per second table of every other source (datasets/sumo_log.py, datasets/uah.py):
    vid, group (file), t, speed_kmh, accel, gap_m, wave_m, leader, traffic_kmh, speed_limit_kmh, vclass, direction

- road axis: first principal axis of all positions; s along it, d across it; a track's direction is the sign of its
  mean ds/dt
- speed: the recorded speed at whole seconds, smoothed over 3 s; acceleration is its time derivative (the UAH way)
- gap: nearest vehicle ahead in the same direction whose body overlaps laterally (|d_i - d_j| below the mean of the
  two widths); bumper to bumper; 0 when nobody is ahead within 100 m; NaN when nobody is seen ahead and the car is
  within 60 m of the downstream end of the stretch (the leader may be outside the picture)
- wave: NaN (no lanes to measure an offset from); the index then leaves the lane term out
- traffic speed: mean speed of the other vehicles of the same direction at the same second
- speed limit: 50 km/h (urban roads in Delhi and Noida)
- pedestrians are removed; bicycles, buses and commercial vehicles count as leaders but are not scored
"""
import numpy as np
import pandas as pd

LIMIT_KMH = 50.0
SCORED = {"Car": "car", "Motorcycle": "moto", "Tuk-Tuk": "auto"}
# width and length (m) where a file gives no vehicle sizes (DEL_4, DEL_5): typical values per class
SIZE = {"Car": (1.8, 4.2), "Motorcycle": (0.8, 2.0), "Tuk-Tuk": (1.4, 3.0), "Medium Vehicle": (2.0, 5.5),
        "Bus": (2.5, 11.0), "Heavy Vehicle": (2.5, 10.0)}


def read(path):
    with open(path, encoding="utf-8", errors="ignore") as f:
        sep = ";" if ";" in f.readline() else ","
    d = pd.read_csv(path, sep=sep, skipinitialspace=True, on_bad_lines="skip", low_memory=False)
    d.columns = [c.strip() for c in d.columns]
    d = d.rename(columns={"Track ID": "tid", "Type": "type", "Track Width [m]": "width", "Track Length [m]": "length",
                          "x [m]": "x", "y [m]": "y", "Speed [km/h]": "speed", "Time [s]": "time"})
    d["type"] = d["type"].astype(str).str.strip()
    d = d[d["type"] != "Pedestrian"]                   # pedestrians are neither scored nor anybody's leader
    for c, k in (("width", 0), ("length", 1)):
        if c not in d:
            d[c] = d["type"].map({t: v[k] for t, v in SIZE.items()}).fillna((1.8, 4.2)[k])
    for c in ("width", "length", "x", "y", "speed", "time"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d.dropna(subset=["tid", "x", "y", "speed", "time"])


def per_second(path, group):
    d = read(path)
    xy = d[["x", "y"]].to_numpy(float)
    c = xy.mean(0)
    u = np.linalg.svd(xy - c, full_matrices=False)[2][0]            # road axis
    d["s"] = (xy - c) @ u
    d["d"] = (xy - c) @ np.array([-u[1], u[0]])
    d["sec"] = np.round(d["time"]).astype(int)
    d = d.loc[(d["time"] - d["sec"]).abs().groupby([d["tid"], d["sec"]]).idxmin()]     # the frame nearest each second
    d = d.sort_values(["tid", "sec"])
    ds = d.groupby("tid")["s"].transform(lambda x: x.diff().mean())
    d["direction"] = np.sign(ds).fillna(1.0)
    d["s_dir"] = d["s"] * d["direction"]                            # increases in the direction of travel
    d["smax"] = d.groupby("direction")["s_dir"].transform("max")
    v = d.groupby("tid")["speed"].transform(lambda x: x.rolling(3, center=True, min_periods=1).mean())
    d["speed_kmh"] = v
    acc = np.zeros(len(d))
    pos = 0
    for _, g in d.groupby("tid", sort=False):           # d is sorted by tid, sec
        n = len(g)
        if n > 2:
            acc[pos:pos + n] = np.clip(np.gradient(g["speed_kmh"].to_numpy() / 3.6, g["sec"].to_numpy(float)), -9, 9)
        pos += n
    d["accel"] = acc
    gaps = np.full(len(d), np.nan)
    traffic = np.full(len(d), np.nan)
    idx = {k: i for i, k in enumerate(d.index)}
    for (sec, dirn), g in d.groupby(["sec", "direction"]):
        S, Dl, W, L = (g[k].to_numpy(float) for k in ("s_dir", "d", "width", "length"))
        V = g["speed_kmh"].to_numpy(float)
        n = len(g)
        if n > 1:
            tot = V.sum()
            tr = (tot - V) / (n - 1)
        else:
            tr = np.full(n, np.nan)
        for i in range(n):
            ahead = (S > S[i]) & (np.abs(Dl - Dl[i]) < (W + W[i]) / 2)
            ahead[i] = False
            if ahead.any():
                j = np.where(ahead)[0][np.argmin(S[ahead])]
                gap = S[j] - S[i] - (L[j] + L[i]) / 2
                g_i = max(gap, 0.1) if gap <= 100 else 0.0
            else:
                g_i = np.nan if g["smax"].iloc[i] - S[i] < 60 else 0.0
            gaps[idx[g.index[i]]] = g_i
            traffic[idx[g.index[i]]] = tr[i]
    out = pd.DataFrame({"vid": group + "/" + d["tid"].astype(int).astype(str), "group": group, "t": d["sec"].astype(float),
                        "speed_kmh": d["speed_kmh"], "accel": d["accel"], "gap_m": gaps, "wave_m": np.nan,
                        "leader": (np.nan_to_num(gaps) > 0).astype(float), "traffic_kmh": traffic,
                        "speed_limit_kmh": LIMIT_KMH, "vclass": d["type"].map(SCORED).fillna("other"),
                        "direction": d["direction"], "environment": "urban", "scenario": "india_real", "label": np.nan,
                        "source": "india_drone"})
    return out.reset_index(drop=True)
