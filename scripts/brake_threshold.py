"""
Is DriveSafe's 0.19 g harsh braking threshold right for our data? (Dr. Daher, 25 Nov)

    python scripts/brake_threshold.py

0.19 g is DriveSafe's "medium" braking level, as seen in the events recorded with UAH (scripts/drivesafe_compare.py): low
0.11 g, medium 0.19 g, high 0.44 g, measured on the phone accelerometer (filtered, 10 Hz).
Our pipeline measures acceleration differently: from GPS speed, once per second, 3 s mean (datasets/uah.py), which
smooths short peaks. This script sweeps the threshold on both signals:
  harsh brakes per km = number of times the deceleration goes above the threshold (rising edges) / km driven
  AUC of that rate, aggressive vs normal UAH trips, and on 60 s windows (drivers pooled)
and reports how often each threshold is exceeded on UAH and on German highways (highD, drone, same 1 s pipeline).
Outputs data/brake_threshold.csv
"""
import glob
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA_DIR  # noqa: E402
from drivesafe_compare import ROOT, auc, label, trips  # noqa: E402

G = 9.81
THRESHOLDS_G = [0.05, 0.08, 0.11, 0.15, 0.19, 0.25, 0.30, 0.44]


def events(decel_g, thr):
    """number of separate moments the deceleration rises above thr"""
    above = decel_g > thr
    return int(np.sum(above[1:] & ~above[:-1]) + above[0]) if len(above) else 0


def phone_decel(trip):
    """phone accelerometer, filtered longitudinal axis (g); sign chosen so braking is positive"""
    a = np.loadtxt(os.path.join(trip, "RAW_ACCELEROMETERS.txt"))
    gps = np.loadtxt(os.path.join(trip, "RAW_GPS.txt"))
    v = np.interp(a[:, 0], gps[:, 0], gps[:, 1]) / 3.6
    dv = np.gradient(v, a[:, 0])
    z = a[:, 7]
    sign = -1.0 if np.corrcoef(z, dv)[0, 1] > 0 else 1.0       # braking = speed falling
    return a[:, 0], sign * z


def main():
    rows, trip_rows = [], []
    clean = pd.read_csv(os.path.join(DATA_DIR, "clean", "uah.csv.gz"))
    for t in trips():
        name = os.path.basename(t)
        lab = label(name)
        if lab == "drowsy":
            continue
        km = float(name.split("-")[1].replace("km", ""))
        tp, phone = phone_decel(t)
        c = clean[clean["vid"] == name].sort_values("t")
        gps_decel = -c["accel"].to_numpy(float) / G
        r = {"trip": name, "label": lab, "km": km}
        for thr in THRESHOLDS_G:
            r[f"phone_{thr}"] = events(phone, thr) / km
            r[f"gps_{thr}"] = events(gps_decel, thr) / km
        trip_rows.append(r)
        # 60 s windows: events per minute
        for start in np.arange(tp[0], tp[-1] - 60, 30):
            m = (tp >= start) & (tp < start + 60)
            mc = (c["t"].to_numpy() >= start) & (c["t"].to_numpy() < start + 60)
            w = {"trip": name, "label": lab}
            for thr in THRESHOLDS_G:
                w[f"phone_{thr}"] = events(phone[m], thr)
                w[f"gps_{thr}"] = events(gps_decel[mc], thr)
            rows.append(w)
    T, W = pd.DataFrame(trip_rows), pd.DataFrame(rows)
    yT, yW = (T["label"] == "aggressive").to_numpy(), (W["label"] == "aggressive").to_numpy()
    hd = pd.read_csv(os.path.join(DATA_DIR, "clean", "highd.csv.gz"), usecols=["accel", "speed_kmh"])
    hd_decel = -hd.loc[hd["speed_kmh"] >= 5, "accel"].to_numpy(float) / G
    out = []
    for thr in THRESHOLDS_G:
        out.append({"threshold_g": thr, "threshold_ms2": round(thr * G, 2),
                    "AUC_trips_phone": auc(T[f"phone_{thr}"], yT), "AUC_trips_gps": auc(T[f"gps_{thr}"], yT),
                    "AUC_windows_phone": auc(W[f"phone_{thr}"], yW), "AUC_windows_gps": auc(W[f"gps_{thr}"], yW),
                    "UAH_normal_brakes_per_km_phone": T.loc[~yT, f"phone_{thr}"].mean(),
                    "UAH_aggr_brakes_per_km_phone": T.loc[yT, f"phone_{thr}"].mean(),
                    "UAH_seconds_above_gps": float(np.mean(-clean["accel"].to_numpy(float) / G > thr)),
                    "highD_seconds_above": float(np.mean(hd_decel > thr))})
    out = pd.DataFrame(out)
    out.to_csv(os.path.join(DATA_DIR, "brake_threshold.csv"), index=False)
    pd.set_option("display.width", 220)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main()
