"""
NGSIM vehicle trajectories of the US Department of Transportation, 10 Hz, in feet.

Reads the combined file of data.transportation.gov (column Location: us-101, i-80, lankershim) or the text files of one
site without a header. The recorded speeds and accelerations are noisy, so both are computed again from the smoothed
positions.
"""
import numpy as np
import pandas as pd

FT = 0.3048
TXT_COLUMNS = ["Vehicle_ID", "Frame_ID", "Total_Frames", "Global_Time", "Local_X", "Local_Y", "Global_X",
               "Global_Y", "v_Length", "v_Width", "v_Class", "v_Vel", "v_Acc", "Lane_ID", "Preceding",
               "Following", "Space_Headway", "Time_Headway"]
_CANON = {c.lower(): c for c in TXT_COLUMNS}
_CANON.update({"space_hdwy": "Space_Headway", "time_hdwy": "Time_Headway", "location": "Location"})
NEEDED = ["Vehicle_ID", "Frame_ID", "Global_Time", "Local_X", "Local_Y", "v_Length", "v_Width", "Lane_ID", "Preceding",
          "Space_Headway"]
OPTIONAL = ["Int_ID", "Section_ID", "Direction", "Movement", "v_Class"]     # streets only
FREEWAYS = ("us-101", "i-80")


def _has_header(path):
    with open(path) as f:
        return any(ch.isalpha() for ch in f.readline())


def read_raw(path, location=None, minutes=None, chunksize=500_000):
    """rows of one site in the units of the file, optionally only its first minutes"""
    if _has_header(path):
        parts = []
        t_min = None                       # earliest time so far, in ms
        for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=False, thousands=","):
            chunk.columns = [_CANON.get(c.strip().lower(), c.strip()) for c in chunk.columns]
            if location and "Location" in chunk.columns:
                chunk = chunk[chunk["Location"].astype(str).str.lower() == location.lower()]
            if len(chunk):
                chunk = chunk[[c for c in NEEDED + OPTIONAL + ["Location"] if c in chunk.columns]]
                if minutes:
                    t_min = min(t_min, chunk["Global_Time"].min()) if t_min is not None else chunk["Global_Time"].min()
                    parts = [p[p["Global_Time"] <= t_min + minutes * 60_000] for p in parts]
                    chunk = chunk[chunk["Global_Time"] <= t_min + minutes * 60_000]
                parts.append(chunk)
        if not parts:
            raise ValueError(f"no rows for location {location!r} in {path}")
        df = pd.concat(parts, ignore_index=True)
    else:
        df = pd.read_csv(path, sep=r"\s+", header=None, names=TXT_COLUMNS, usecols=range(18))
        df = df[NEEDED]
    df = _split_periods(df)
    df = df.drop_duplicates(["Vehicle_ID", "Frame_ID"])
    df["t"] = (df["Global_Time"] - df["Global_Time"].min()) / 1000.0
    if minutes:
        df = df[df["t"] <= minutes * 60.0]
    return df


def _split_periods(df):
    """number the vehicles by recording period, because every period starts again with the same vehicle numbers"""
    start = np.round((df["Global_Time"] - 100 * df["Frame_ID"]) / 30_000.0)    # start of the period
    periods = np.sort(start.unique())
    if len(periods) <= 1:
        return df
    k = pd.Series(np.searchsorted(periods, start) + 1, index=df.index)
    df = df.copy()
    df["Vehicle_ID"] = k * 100_000 + df["Vehicle_ID"]
    df["Preceding"] = np.where(df["Preceding"] > 0, k * 100_000 + df["Preceding"], 0)
    return df


def trajectories(raw, smooth_s=1.0, planar=False):
    """
    Position, speed, acceleration, gap and lane offset of every vehicle, in metres and seconds.

    planar: for streets, where vehicles turn. The speed then follows the path in both directions, and the lane centre is
    taken for every 10 m, because the streets curve.
    """
    d = raw.sort_values(["Vehicle_ID", "t"]).copy()
    d["pos"] = d["Local_Y"] * FT
    d["x_lat"] = d["Local_X"] * FT
    win = max(1, int(round(smooth_s / 0.1)))
    g = d.groupby("Vehicle_ID", sort=False)
    d["pos_s"] = g["pos"].transform(lambda s: s.rolling(win, center=True, min_periods=1).mean())
    d["lat_s"] = g["x_lat"].transform(lambda s: s.rolling(win, center=True, min_periods=1).mean())

    def deriv(frame, col):
        tt = frame["t"].to_numpy()
        yy = frame[col].to_numpy()
        return pd.Series(np.gradient(yy, tt) if len(tt) > 2 else np.zeros(len(tt)), index=frame.index)

    d["speed"] = g.apply(lambda f: deriv(f, "pos_s"), include_groups=False).reset_index(level=0, drop=True)
    if planar:
        vx = g.apply(lambda f: deriv(f, "lat_s"), include_groups=False).reset_index(level=0, drop=True)
        d["speed"] = np.hypot(d["speed"], vx)
    d["speed"] = d["speed"].clip(lower=0.0)
    lengths = d[["Vehicle_ID", "Frame_ID", "v_Length"]].rename(
        columns={"Vehicle_ID": "Preceding", "v_Length": "lead_len"})
    d = d.merge(lengths, on=["Preceding", "Frame_ID"], how="left")
    gap = (d["Space_Headway"] - d["lead_len"].fillna(15.0)) * FT
    d["gap"] = np.where((d["Preceding"] > 0) & (d["Space_Headway"] > 0), gap.clip(lower=0.1), 0.0)

    # the lane centre is the median position across the road
    keys = ["Lane_ID"]
    if planar:
        d["_ybin"] = np.floor(d["pos_s"] / 10.0)
        keys = keys + [c for c in ("Direction", "Section_ID") if c in d.columns] + ["_ybin"]
    d["wave"] = (d["lat_s"] - d.groupby(keys)["lat_s"].transform("median")).abs()

    d["accel"] = _acceleration(d)

    extra = [c for c in OPTIONAL if c in d.columns] if planar else []
    return d.rename(columns={"Vehicle_ID": "vehicle_id", "Lane_ID": "lane"})[
        ["t", "vehicle_id", "lane", "pos", "speed", "accel", "gap", "wave"] + extra].reset_index(drop=True)


def _acceleration(d):
    """as in the other recordings: mean speed of every second, smoothed over 3 s, then its derivative"""
    key = pd.DataFrame({"vid": d["Vehicle_ID"].to_numpy(), "sec": np.floor(d["t"].to_numpy()).astype(int),
                        "v": d["speed"].to_numpy()})
    ps = key.groupby(["vid", "sec"], sort=True)["v"].mean().reset_index()
    ps["v"] = ps.groupby("vid")["v"].transform(lambda s: s.rolling(3, center=True, min_periods=1).mean())

    def slope(g):
        v, sec = g["v"].to_numpy(), g["sec"].to_numpy(dtype=float)
        return pd.Series(np.gradient(v, sec) if len(g) > 1 else np.zeros(len(g)), index=g.index)

    ps["a"] = ps.groupby("vid", group_keys=False).apply(slope, include_groups=False).clip(-9.0, 9.0)
    return key.merge(ps[["vid", "sec", "a"]], on=["vid", "sec"], how="left")["a"].fillna(0.0).to_numpy()


def per_second(traj):
    """the row of every whole second"""
    s = traj[np.isclose(traj["t"] % 1.0, 0.0, atol=0.05)].copy()
    s["t"] = np.round(s["t"])
    s = s.drop_duplicates(["vehicle_id", "t"])
    out = pd.DataFrame({"t": s["t"], "vehicle_id": s["vehicle_id"], "speed_kmh": s["speed"] * 3.6,
                        "accel": s["accel"], "gap_m": s["gap"], "wave_m": s["wave"], "lane": s["lane"],
                        "pos": s["pos"], "label": "unlabelled"})
    for c in OPTIONAL:
        if c in s.columns:
            out[c] = s[c].to_numpy()
    return out.reset_index(drop=True)
