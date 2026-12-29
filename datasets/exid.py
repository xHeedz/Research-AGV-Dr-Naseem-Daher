"""
exiD: drone recordings of German motorway entries and exits, 25 Hz (Moers et al., IV 2022; levelXdata licence).

Files of recording XX: XX_recordingMeta.csv, XX_tracksMeta.csv and XX_tracks.csv. The gap is the distance to the vehicle
ahead given in the file, the lane offset the distance of the vehicle centre from the lane centre.
"""
import glob
import os

import numpy as np
import pandas as pd

SCORED = ("car", "van", "truck", "bus", "truck_bus")
COLS = ["frame", "trackId", "lonVelocity", "latLaneCenterOffset", "leadId", "leadDHW"]


def recordings(root):
    return sorted(os.path.basename(p)[:2] for p in glob.glob(os.path.join(root, "*_tracks.csv")))


def read_recording(root, rec):
    meta = pd.read_csv(os.path.join(root, f"{rec}_recordingMeta.csv")).iloc[0]
    tmeta = pd.read_csv(os.path.join(root, f"{rec}_tracksMeta.csv"), usecols=["trackId", "class"])
    tr = pd.read_csv(os.path.join(root, f"{rec}_tracks.csv"), usecols=COLS)
    return meta, tmeta, tr


def per_second(root, rec):
    """one row per scored vehicle and second of one recording"""
    meta, tmeta, tr = read_recording(root, rec)
    fps = int(round(float(meta["frameRate"])))
    tr = tr.merge(tmeta, on="trackId")
    tr = tr[tr["class"].isin(SCORED) & (tr["frame"] % fps == 0)].sort_values(["trackId", "frame"])
    limit = float(meta["speedLimit"])
    frames = []
    for vid, g in tr.groupby("trackId", sort=False):
        t = g["frame"].to_numpy(float) / fps
        v = pd.Series(np.abs(g["lonVelocity"].to_numpy(float))).rolling(3, center=True, min_periods=1).mean().to_numpy()
        accel = np.clip(np.gradient(v, t), -9.0, 9.0) if len(t) > 2 else np.zeros_like(v)
        lead = (g["leadId"].to_numpy() >= 0) & (g["leadDHW"].to_numpy() > 0)
        frames.append(pd.DataFrame({
            "t": t, "vehicle_id": f"{rec}_{vid}", "speed_kmh": v * 3.6, "accel": accel,
            "gap_m": np.where(lead, g["leadDHW"].to_numpy(float), 0.0),
            "wave_m": np.abs(g["latLaneCenterOffset"].to_numpy(float)),
            "class": g["class"].iloc[0], "recording": rec,
            "speed_limit_kmh": limit * 3.6 if limit > 0 else np.nan,
            "label": "unlabelled"}))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
