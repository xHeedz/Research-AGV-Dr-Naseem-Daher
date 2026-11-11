"""
US to Germany on real data (Dr. Daher, 11 Nov): fit on American freeways, test on German ones, and check which of the
proposed changes help the transfer: the order of the speed term (v, v^2, v^3, the KAN direction), going with the flow
(speed against the surrounding traffic and the limit), and context (fast lane, queue) with its own weights for absolute
speed and lane waviness.

    python scripts/us_to_german.py

Data: US = NGSIM US-101 and I-80 (data/clean/ngsim_us_101.csv.gz, ngsim_i_80.csv.gz); Germany = highD (with lanes) and
exiD (no lane ids). No driver labels anywhere, so the task is the one of scripts/german_real.py: from the first half of
a car's track, predict whether it breaks a rule in the second half (headway under 0.9 s or 20% or more over the
limit in at least half of the seconds). Tracks of at least 10 s. Every third recording of highD and exiD is the test.
Features (means over the first half): v = speed / 150 in three orders, a^2 or |a| / 5, gap term, lane offset term,
flow = speed against the traffic around (signed, clipped to +-1), limit term, fast = share of seconds in the leftmost
lane, queue = share of seconds with the traffic under 60 km/h, and v x fast, lane x fast.
Models: logistic regression (standardized inputs, L2), fitted on the US tracks ("US -> DE") or on the highD training
recordings ("DE -> DE", the ceiling). Baselines: persistence (first half violation share), reference formula.
Outputs data/us_to_german.csv (AUC per feature set and test), data/us_to_german_weights.csv
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA_DIR  # noqa: E402
from datasets.signals import add_signals  # noqa: E402
from datasets.windows import per_second_terms  # noqa: E402
from drivesafe_compare import auc, logistic  # noqa: E402
from model.aggressiveness_model import REF_WEIGHTS, reference_score  # noqa: E402

CLEAN = os.path.join(DATA_DIR, "clean")
SOURCES = {"US-101": ("ngsim_us_101", "US"), "I-80": ("ngsim_i_80", "US"), "highD": ("highd", "DE"), "exiD": ("exid", "DE"),
           "SUMO US-style": ("planted", "USSIM")}
SIM_SCENARIOS = ("highway_low", "highway_medium", "jam_jam", "merge_medium")   # freeway scenarios, seeds 0 to 6
SIM_CARS = 8000
TRAIN = {"US real (NGSIM)": ("US",), "US real + SUMO US-style": ("US", "USSIM"), "SUMO US-style only": ("USSIM",)}
HEADWAY_S, OVER_LIMIT, VIOLATOR, MIN_S, QUEUE_KMH = 0.9, 0.2, 0.5, 10, 60.0
SETS = {
    "reference terms (v)": ["v1", "a2", "g", "l"],
    "speed squared (v²)": ["v2", "a2", "g", "l"],
    "speed cubed (v³)": ["v3", "a2", "g", "l"],
    "KAN shapes (v³, |a|)": ["v3", "a1", "g", "l"],
    "flow instead of speed": ["flow", "lim", "a2", "g", "l"],
    "speed + flow": ["v1", "flow", "lim", "a2", "g", "l"],
    "speed + flow + context": ["v1", "flow", "lim", "a2", "g", "l", "fast", "queue", "v_fast", "l_fast"],
}


def lane_from_left(d, name):
    if name == "highD":
        mn = d.groupby(["group", "direction"])["lane"].transform("min")
        mx = d.groupby(["group", "direction"])["lane"].transform("max")
        return np.where(d["direction"] == 1, mx - d["lane"] + 1, d["lane"] - mn + 1)
    if name in ("US-101", "I-80"):
        return d["lane"].to_numpy(float)                  # NGSIM Lane_ID: 1 = leftmost
    if name == "SUMO US-style":                          # SUMO lane index: 0 = rightmost
        run = d["vid"].astype(str).str.split("/").str[0]
        n = d.groupby([run, d["edge"] if "edge" in d else run])["lane"].transform("max") + 1 if "edge" in d else \
            d.groupby(run)["lane"].transform("max") + 1
        return (n - d["lane"]).to_numpy(float)
    return np.full(len(d), np.nan)


def tracks(name):
    file, country = SOURCES[name]
    raw = pd.read_csv(os.path.join(CLEAN, f"{file}.csv.gz"))
    if name == "SUMO US-style":
        raw = raw[raw["scenario"].isin(SIM_SCENARIOS) & (raw["group"].astype(int) <= 6) & (raw["lane"] >= 0)]
        keep = pd.Series(raw["vid"].unique()).sample(SIM_CARS, random_state=0)
        raw = raw[raw["vid"].isin(keep)]
    d = add_signals(per_second_terms(raw))
    d["lfl"] = lane_from_left(d, name)
    v = d["speed_kmh"] / 3.6
    thw = np.where(d["gap_m"] > 0, d["gap_m"] / v.clip(lower=0.5), np.inf)
    d["broken"] = (thw < HEADWAY_S) | (d["rel_limit"].fillna(-1) >= OVER_LIMIT)
    d["v1"] = (d["speed_kmh"] / 150).clip(upper=1)
    d["v2"], d["v3"] = d["v1"] ** 2, d["v1"] ** 3
    d["a1"] = (d["accel"].abs() / 5).clip(upper=1)
    d["flow"] = d["rel_traffic"].clip(-1, 1)
    d["lim"] = d["t_rel_limit"].fillna(0.0)
    d["fast"] = (d["lfl"] == 1).astype(float).where(d["lfl"].notna(), 0.0)
    d["queue"] = (d["traffic_kmh"] < QUEUE_KMH).astype(float).where(d["traffic_kmh"].notna(), 0.0)
    d["v_fast"], d["l_fast"] = d["v1"] * d["fast"], d["t_wave"].fillna(0) * d["fast"]
    d = d.rename(columns={"t_accel2": "a2", "t_prox2": "g", "t_wave": "l"})
    d = d.sort_values(["vid", "t"])
    d["i"] = d.groupby("vid").cumcount()
    d["n"] = d.groupby("vid")["t"].transform("size")
    d = d[d["n"] >= MIN_S]
    first, second = d[d["i"] < d["n"] // 2], d[d["i"] >= d["n"] // 2]
    cols = ["v1", "v2", "v3", "a1", "a2", "g", "l", "flow", "lim", "fast", "queue", "v_fast", "l_fast",
            "t_speed", "t_ttc", "t_rel_traffic", "t_idm"]
    f = first.groupby("vid")[cols].mean()
    f["past"] = first.groupby("vid")["broken"].mean()
    f["z"] = second.groupby("vid")["broken"].mean()
    f["group"] = first.groupby("vid")["group"].first().astype(str)
    f["speed_kmh"] = first.groupby("vid")["speed_kmh"].mean()
    f["ref"] = reference_score(f[["t_speed", "a2", "g", "l"]].to_numpy(float), REF_WEIGHTS)
    f["y"] = (f["z"] >= VIOLATOR).astype(int)
    f["source"], f["country"] = name, country
    return f.reset_index()


def main():
    parts = [tracks(n) for n in SOURCES]
    for p in parts:
        print(f"{p['source'].iloc[0]}: {len(p)} cars, violators {p['y'].mean():.1%}, median speed {p['speed_kmh'].median():.0f} km/h,"
              f" fast lane share {p['fast'].mean():.2f}, queue share {p['queue'].mean():.2f}", flush=True)
    d = pd.concat(parts, ignore_index=True)
    feat = sorted({c for cols in SETS.values() for c in cols})
    print("missing share per feature:", d[feat].isna().mean().round(3).to_dict(), flush=True)
    d[feat] = d[feat].fillna(0.0)         # unknown term (no car ahead seen, no traffic around, no limit): no evidence
    us = d[d["country"] == "US"]
    print("training sources:", {k: int(d["country"].isin(v).sum()) for k, v in TRAIN.items()}, flush=True)
    tests = {}
    for name in ("highD", "exiD"):
        x = d[d["source"] == name]
        held = set(sorted(x["group"].unique())[::3])
        tests[name] = (x[~x["group"].isin(held)], x[x["group"].isin(held)])
    rows = [{"features": "persistence (first half share)", "fit": "none", **{t: auc(te["past"], te["y"]) for t, (_, te) in tests.items()},
             "US (in sample)": auc(us["past"], us["y"])},
            {"features": "reference formula (fixed weights)", "fit": "none",
             **{t: auc(te["ref"], te["y"]) for t, (_, te) in tests.items()}, "US (in sample)": auc(us["ref"], us["y"])}]
    weights = []
    for name, cols in SETS.items():
      for src_name, countries in TRAIN.items():
        src = d[d["country"].isin(countries)]
        X = src[cols].to_numpy(float)
        r = {"features": name, "fit": f"{src_name} -> DE"}
        for t, (tr, te) in tests.items():
            if t == "exiD" and "fast" in cols:
                r[t] = np.nan                    # exiD has no lane ids
                continue
            r[t] = auc(logistic(X, src["y"].to_numpy(float), te[cols].to_numpy(float)), te["y"])
        r["US (in sample)"] = auc(logistic(X, src["y"].to_numpy(float), us[cols].to_numpy(float)), us["y"])
        rows.append(r)
      if True:
        tr, te = tests["highD"]
        rows.append({"features": name, "fit": "DE -> DE (highD)",
                     "highD": auc(logistic(tr[cols].to_numpy(float), tr["y"].to_numpy(float), te[cols].to_numpy(float)), te["y"])})
        for fit_name, src in (("US", us), ("US + SUMO", d[d["country"].isin(("US", "USSIM"))]), ("highD", tr)):
            Xs = src[cols].to_numpy(float)
            mu, sd = Xs.mean(axis=0), Xs.std(axis=0) + 1e-9
            # standardized coefficients: logistic on the standardized inputs, read back from a tiny probe
            A = np.c_[np.ones(len(Xs)), (Xs - mu) / sd]
            w = np.zeros(A.shape[1])
            y = src["y"].to_numpy(float)
            for _ in range(200):
                p = 1 / (1 + np.exp(-np.clip(A @ w, -30, 30)))
                H = A.T @ (A * (p * (1 - p))[:, None]) + 1e-2 * len(A) * np.eye(len(w))
                w += np.linalg.solve(H, A.T @ (y - p) - 1e-2 * len(A) * w)
            weights.append({"features": name, "fitted_on": fit_name, **dict(zip(cols, np.round(w[1:], 3)))})
        print(name, [(r["fit"], round(r["highD"], 3)) for r in rows[-4:]], flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(DATA_DIR, "us_to_german.csv"), index=False)
    pd.DataFrame(weights).to_csv(os.path.join(DATA_DIR, "us_to_german_weights.csv"), index=False)
    print(out.round(3).to_string(index=False))
    print(pd.DataFrame(weights).to_string(index=False))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main()
