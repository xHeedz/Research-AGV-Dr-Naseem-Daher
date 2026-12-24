"""
The model of scripts/transfer_three_countries.py (index + three cues, fitted on simulated US roads only) applied to
real recordings without labels: NGSIM US-101 and I-80 (United States, freeway), highD (Germany, motorway), inD
(Germany, intersections), rounD (Germany, roundabouts), and the IIT Delhi drone data (India, urban arterial; built here
from the downloaded files with datasets/india_drone.py into data/clean/india_drone.csv.gz).

    python scripts/transfer_real_roads.py

No labels exist, so the test of the report is used (Section on judging without labels): from the first half of a
car's track, does the model predict that the car will break a clear rule in the second half? A rule is broken in a
second with a time headway under 0.9 s or a speed 20% or more above the limit; a car counts as a violator when this
holds in at least half of its second half seconds. Tracks of at least 10 moving seconds.

Each road is compared only with its own traffic (adaptation level L1: medians and interquartile ranges of the
unlabelled cars of that recording set, per vehicle class in India); the weights are the US weights. Baseline:
persistence, the share of first half seconds with a rule broken, which sees the rule itself and is therefore the
upper reference rather than a competitor. Outputs data/transfer_real_roads.csv
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA_DIR  # noqa: E402
from transfer_three_countries import INPUTS, auc, logit, per_car  # noqa: E402

CLEAN = os.path.join(DATA_DIR, "clean")
INDIA_RAW = os.path.abspath(os.path.join(DATA_DIR, "..", "..", "22-12-2026", "india_drone_iitd"))
ROADS = [("NGSIM US-101", "US", "ngsim_us_101"), ("NGSIM I-80", "US", "ngsim_i_80"), ("highD", "DE", "highd"),
         ("inD", "DE", "ind"), ("rounD", "DE", "round"), ("Delhi and Noida", "IN", "india_drone")]
HEADWAY_S, OVER_LIMIT, VIOLATOR, MIN_S = 0.9, 0.2, 0.5, 10


def india_table():
    path = os.path.join(CLEAN, "india_drone.csv.gz")
    if not os.path.exists(path):
        from datasets.india_drone import per_second
        parts = [per_second(f, os.path.basename(f).split(".")[0]) for f in sorted(glob.glob(os.path.join(INDIA_RAW, "*.csv")))]
        pd.concat(parts, ignore_index=True).to_csv(path, index=False)
    return pd.read_csv(path)


def load(name):
    d = india_table() if name == "india_drone" else pd.read_csv(os.path.join(CLEAN, f"{name}.csv.gz"))
    if name == "india_drone":
        d = d[d["vclass"] != "other"]
    for c in ("lane", "traffic_kmh", "speed_limit_kmh", "wave_m"):
        if c not in d:
            d[c] = np.nan
    d = d.assign(label="unknown", scenario=d.get("scenario", name), group=0)
    return d[d["speed_kmh"] >= 5].sort_values(["vid", "t"])


def halves(d):
    """first half rows (input) and the violator flag from the second half (truth), per car"""
    d = d.copy()
    d["k"] = d.groupby("vid").cumcount()
    n = d.groupby("vid")["k"].transform("size")
    d = d[n >= MIN_S]
    n = n[n >= MIN_S]
    v = d["speed_kmh"] / 3.6
    thw = (d["gap_m"] / np.maximum(v, 0.5)).where(d["gap_m"] > 0)
    over = (d["speed_kmh"] - d["speed_limit_kmh"]) / d["speed_limit_kmh"] >= OVER_LIMIT
    d["broken"] = (thw < HEADWAY_S).fillna(False) | over.fillna(False)
    first = d["k"] < n // 2
    z = d[~first].groupby("vid")["broken"].mean()
    past = d[first].groupby("vid")["broken"].mean()
    return d[first], (z >= VIOLATOR).astype(int), past


def main():
    w = json.load(open(os.path.join(DATA_DIR, "transfer_three_countries_weights.json")))["T120 US relative"]
    wv = np.array([w["bias"]] + [w[c] for c in INPUTS])
    rows = []
    only = sys.argv[1:]
    for road, ctry, name in ROADS:
        if only and name not in only:
            continue
        d = load(name)
        first, y, past = halves(d)
        cars = per_car(first.assign(scenario="real_" + name), T=10 ** 6, min_s=MIN_S // 2)
        cars["vclass"] = d.groupby("vid")["vclass"].first().reindex(cars.index).fillna("car") if "vclass" in d else "car"
        key = cars["vclass"]
        med = cars.groupby(key)[INPUTS].median()
        iqr = cars.groupby(key)[INPUTS].quantile(0.75) - cars.groupby(key)[INPUTS].quantile(0.25)
        iqr = iqr.where(iqr > 0, cars.groupby(key)[INPUTS].std())   # e.g. short headways: 0 for most cars on inD
        X = np.column_stack([((cars[c].fillna(key.map(med[c])) - key.map(med[c])) / key.map(iqr[c]).replace(0, np.nan))
                             .fillna(0).clip(-10, 10) for c in INPUTS])
        s = logit(wv, X)
        yy = y.reindex(cars.index).to_numpy()
        pp = past.reindex(cars.index).to_numpy()
        ok = ~np.isnan(yy)
        yy, s, pp, idx = yy[ok].astype(int), s[ok], pp[ok], cars.index[ok]
        r = dict(road=road, country=ctry, cars=int(len(yy)), violators=int(yy.sum()),
                 auc_model=auc(yy, s) if 0 < yy.sum() < len(yy) else np.nan,
                 auc_index_only=auc(yy, cars.loc[idx, "score"].to_numpy()) if 0 < yy.sum() < len(yy) else np.nan,
                 auc_persistence=auc(yy, pp) if 0 < yy.sum() < len(yy) else np.nan,
                 median_track_s=float(d.groupby("vid").size().median()))
        rows.append(r)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(DATA_DIR, "transfer_real_roads.csv"), index=False)


if __name__ == "__main__":
    main()
