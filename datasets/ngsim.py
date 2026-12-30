"""
NGSIM vehicle trajectories of the US Department of Transportation, 10 Hz, in feet.

Reads the combined file of data.transportation.gov (column Location: us-101, i-80, lankershim) or the text files of one
site without a header. The recorded speeds and accelerations are noisy, so both are computed again from the positions.
"""
import numpy as np
import pandas as pd

from datasets.past import acceleration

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


def _last_second(d, columns):
    """
    Straight line through the positions of the last second of every row (up to 11 rows, 0.1 s apart).

    Returns the slope and the mean of every column; both are unknown with fewer than 5 positions.
    """
    vid, t = d["Vehicle_ID"].to_numpy(), d["t"].to_numpy()
    values = d[columns].to_numpy(float)
    n, st, stt = np.zeros(len(d)), np.zeros(len(d)), np.zeros(len(d))
    sy, sty = np.zeros(values.shape), np.zeros(values.shape)
    for back in range(11):
        now, before = np.arange(back, len(d)), np.arange(len(d) - back)
        ok = (vid[now] == vid[before]) & (t[now] - t[before] <= 1.05)
        now, before = now[ok], before[ok]
        age, y = t[before] - t[now], values[before] - values[now]
        n[now] += 1
        st[now] += age
        stt[now] += age ** 2
        sy[now] += y
        sty[now] += age[:, None] * y
    with np.errstate(invalid="ignore", divide="ignore"):
        slope = (n[:, None] * sty - st[:, None] * sy) / (n * stt - st ** 2)[:, None]
    few = n < 5
    slope[few] = np.nan
    mean = sy / n[:, None] + values
    mean[few] = np.nan
    return slope, mean


def _lane_place(d):
    """lane, and on streets, which curve, also the direction, the section and the stretch of 10 m"""
    keys = ["Lane_ID"]
    if "stretch" in d:
        keys = keys + [c for c in ("Direction", "Section_ID") if c in d.columns] + ["stretch"]
    return keys


def lane_centres(raw):
    """median position across the road in every lane of a freeway"""
    return (raw["Local_X"] * FT).groupby(raw["Lane_ID"]).median()


def trajectories(raw, planar=False, centres=None):
    """
    Position, speed, gap and lane offset of every vehicle, in metres and seconds.

    The speed is the slope of a straight line through the positions of the last second. planar: for streets, where
    vehicles turn. The speed then follows the path in both directions, and the lane centre is taken for every 10 m.
    centres: lane centres of a freeway measured on other minutes (lane_centres).
    """
    d = raw.sort_values(["Vehicle_ID", "t"]).reset_index(drop=True)
    d["pos"], d["x_lat"] = d["Local_Y"] * FT, d["Local_X"] * FT
    slope, mean = _last_second(d, ["pos", "x_lat"])
    d["speed"] = np.clip(np.hypot(slope[:, 0], slope[:, 1]) if planar else slope[:, 0], 0.0, None)
    d["lat"] = mean[:, 1]
    if planar:
        d["stretch"] = np.floor(d["pos"] / 10.0)
    lengths = d[["Vehicle_ID", "Frame_ID", "v_Length"]].rename(
        columns={"Vehicle_ID": "Preceding", "v_Length": "lead_len"})
    d = d.merge(lengths, on=["Preceding", "Frame_ID"], how="left")
    gap = (d["Space_Headway"] - d["lead_len"].fillna(15.0)) * FT
    d["gap"] = np.where((d["Preceding"] > 0) & (d["Space_Headway"] > 0), gap.clip(lower=0.1), 0.0)
    centre = d.groupby(_lane_place(d))["x_lat"].transform("median") if centres is None else d["Lane_ID"].map(centres)
    d["wave"] = (d["lat"] - centre).abs()
    extra = [c for c in OPTIONAL if c in d.columns] if planar else []
    return d.rename(columns={"Vehicle_ID": "vehicle_id", "Lane_ID": "lane"})[
        ["t", "vehicle_id", "lane", "pos", "speed", "gap", "wave"] + extra]


def per_second(traj):
    """the row of every whole second"""
    s = traj[np.isclose(traj["t"] % 1.0, 0.0, atol=0.05)].copy()
    s["t"] = np.round(s["t"])
    s = s.drop_duplicates(["vehicle_id", "t"])
    accel, time, speed = np.full(len(s), np.nan), s["t"].to_numpy(), s["speed"].to_numpy()
    for i in s.groupby("vehicle_id", sort=False).indices.values():
        accel[i] = acceleration(speed[i], time[i])
    out = pd.DataFrame({"t": s["t"], "vehicle_id": s["vehicle_id"], "speed_kmh": s["speed"] * 3.6,
                        "accel": accel, "gap_m": s["gap"], "wave_m": s["wave"], "lane": s["lane"],
                        "pos": s["pos"], "label": "unlabelled"})
    for c in OPTIONAL:
        if c in s.columns:
            out[c] = s[c].to_numpy()
    return out.reset_index(drop=True)
