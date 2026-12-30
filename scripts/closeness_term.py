"""
Section III.A: is closeness measured in metres, in seconds, or as a mix?

    python scripts/closeness_term.py

Means over windows of 10 s that start every 5 s, scored with the first weights of the index (0.5, 0.2, 0.8, 0.4). Data: the
UAH drivers (instructed) and the simulated drivers of seeds 0 to 9 (planted type), read from data/recordings/uah and
data/simulated/us.

Writes results/closeness_mix.csv      AUC for every share alpha of the metres, per kind of road
       results/closeness_uah.csv      AUC of every UAH driver with metres and with seconds
       results/closeness_density.csv  score of the simulated drivers from light traffic to a jam
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from datasets import uah  # noqa: E402
from model.statistics import auc  # noqa: E402
from paths import RECORDINGS_DIR, SIMULATION_DIR, result  # noqa: E402

FIRST_WEIGHTS = np.array([0.5, 0.2, 0.8, 0.4])         # squared speed, acceleration, closeness, lane offset
TERMS = ["speed", "acceleration", "metres", "seconds", "lane offset"]
FIT_SEEDS, ALPHAS = range(7), np.round(np.arange(0, 1.01, 0.1), 1)
ROADS = {"highway": "highway", "jam": "highway", "merge": "highway", "urban": "urban", "roundabout": "urban",
         "weather": "weather"}


def windows(d):
    """means of the terms over every window of one vehicle that has at least 6 of its 10 seconds and is moving"""
    t, v, gap = (d[c].to_numpy(float) for c in ("t", "speed_kmh", "gap_m"))
    headway = np.where(gap > 0, gap / np.maximum(v / 3.6, 0.5), np.inf)
    x = np.c_[np.minimum(v / 150, 1) ** 2, np.minimum(np.abs(d["accel"]) / 5, 1),
              np.where(gap > 0, np.clip(1 - gap / 50, 0, 1), 0) ** 2,
              np.where(v / 3.6 >= 0.5, np.clip(1 - headway / 3, 0, 1), 0) ** 2, np.minimum(np.abs(d["wave_m"]) / 1.5, 1), v]
    rows, start = [], t[0]
    while start + 10 <= t[-1]:
        inside = (t >= start) & (t < start + 10)
        if inside.sum() >= 6:
            rows.append(np.nanmean(x[inside], axis=0))
        start += 5
    out = pd.DataFrame(rows, columns=TERMS + ["speed_kmh"])
    return out[out["speed_kmh"] >= 5]


def score(w, alpha):
    closeness = alpha * w["metres"] + (1 - alpha) * w["seconds"]
    x = np.c_[w["speed"], w["acceleration"], closeness, w["lane offset"]]
    return pd.Series(np.minimum(100 * x @ FIRST_WEIGHTS, 100), index=w.index)


def uah_windows():
    return pd.concat([windows(uah.load_trip(t)).assign(label=t["behavior"], driver=t["driver"], road=t["environment"])
                      for t in uah.find_trips(os.path.join(RECORDINGS_DIR, "uah"))], ignore_index=True)


def simulated_windows():
    parts = []
    for path in sorted(glob.glob(os.path.join(SIMULATION_DIR, "us", "*_s*.per_second.csv.gz"))):
        scenario, density, seed = os.path.basename(path).split(".")[0].split("_")
        for _, g in pd.read_csv(path).groupby("vehicle_id", sort=False):
            if len(g) >= 10:
                parts.append(windows(g).assign(label=g["label"].iloc[0], road=ROADS[scenario], density=density,
                                               setting=f"{scenario}_{density}", seed=int(seed[1:])))
    return pd.concat(parts, ignore_index=True)


def binary_auc(w, alpha):
    w = w[w["label"].isin(["normal", "aggressive"])]
    return auc(score(w, alpha), w["label"] == "aggressive") if len(w) else np.nan


def save(rows, name):
    d = pd.DataFrame(rows)
    d.to_csv(result(name), index=False, float_format="%.4f")
    print(d.round(3).to_string(index=False), "\n")
    return d


def main():
    real, simulated = uah_windows(), simulated_windows()
    fit = simulated["seed"].isin(FIT_SEEDS)
    mix = save([{"road": r, "alpha": a, "auc_simulated": binary_auc(simulated[fit & (simulated["road"] == r)], a),
                 "auc_simulated_other_seeds": binary_auc(simulated[~fit & (simulated["road"] == r)], a),
                 "auc_uah": binary_auc(real[real["road"] == r], a)} for r in ("highway", "urban", "weather") for a in ALPHAS],
               "closeness_mix.csv")
    mean = mix[["auc_simulated", "auc_uah"]].mean(axis=1)
    chosen = {r: float(mix.loc[mean[g.index].idxmax(), "alpha"]) for r, g in mix.groupby("road")}
    print("chosen share of the metres:", chosen, "\n")

    drivers = save([{"driver": d, "metres": binary_auc(g, 1), "seconds": binary_auc(g, 0)} for d, g in real.groupby("driver")],
                   "closeness_uah.csv")
    print("mean of the six drivers:", drivers[["metres", "seconds"]].mean().round(3).to_dict(), "\n")

    rows = []
    for setting in ("highway_low", "highway_medium", "jam_jam"):
        w = simulated[simulated["setting"] == setting]
        for name, alpha in (("metres", 1), ("seconds", 0)):
            s = score(w, alpha).groupby([w["label"], w["seed"]]).median().groupby("label").mean() if len(w) else {}
            rows.append({"closeness in": name, "traffic": setting.split("_")[1], **dict(s)})
    save(rows, "closeness_density.csv")


if __name__ == "__main__":
    main()
