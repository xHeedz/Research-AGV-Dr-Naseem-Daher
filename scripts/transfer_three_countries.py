"""
Moving the index from American roads to German and Indian roads, step by step, on simulated drivers whose type is
known (scripts/planted_drivers.py): US calibrated roads (highway low and medium, jam, merge, intersection with traffic
lights, roundabout, bad weather), the German autobahn, and the Indian arterial and junction calibrated on the IIT Delhi
drone data.

    python scripts/transfer_three_countries.py

Task: is a car driven by an aggressive driver? (aggressive against normal and conservative), one decision per car
from its first T seconds of driving (T = 60 s, and 120 s as a longer observation; at least 30 s).

Inputs per car (identical for every source, real or simulated):
    the four terms of the final index (model/final_index.py), averaged over the watched seconds: v^2, a, g^2, l
    three cues: speed above the surrounding traffic (mean of the positive part of (v - traffic) / traffic),
                share of following seconds with a time headway below 1 s, 90th percentile of |acceleration|
                (lane changes per minute were tried as a fourth cue and left out: no gain on the validation seeds)
    vehicle class: in Indian traffic every input is compared with vehicles of the same class (car, motorcycle,
                   rickshaw), since a drone or a camera sees the class

Splits by random seed (never by car of the same run): fit on seeds 0 to 4, choose variants on seeds 5 and 6, test on
seeds 7 to 9. Variants were compared on seeds 5 and 6 only. Seeds 10 to 14 were simulated later as a second test
(data/clean/planted_fresh.csv.gz). The equal country weight of L3 was adopted after seeds 7 to 14 had been looked at
(again chosen on seeds 5 and 6), so seeds 15 to 19 were simulated after that last change and scored once: the final test.

Adaptation levels (each uses only what is named):
    L0  model fitted on US roads, cut off fitted on US roads
    L1  as L0, every input expressed relative to the local traffic: (x - local median) / local interquartile range,
        computed on unlabelled local cars of seeds 0 to 4 (no labels of the new road)
    L2  as L1, cut off placed on labelled local drivers of seeds 0 to 4
    L3  model refitted on US seeds 0 to 4 plus labelled local drivers of seeds 0 to 4, the two countries with the
        same total weight (otherwise the larger US set dominates), local cut off

Models: "index" (the final formula, only its cut off is fitted) and "index + cues" (logistic regression with balanced
class weights on the seven inputs). Outputs data/transfer_three_countries.csv and
data/transfer_three_countries_weights.json.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from paths import DATA_DIR  # noqa: E402
from model.final_index import ALPHA, closeness, index_score  # noqa: E402

CLEAN = os.path.join(DATA_DIR, "clean")
COLS = ["vid", "group", "label", "environment", "scenario", "t", "speed_kmh", "accel", "gap_m", "wave_m", "traffic_kmh",
        "lane"]
TERMS = ["tv", "ta", "tg", "tl"]
CUES = ["rel_p", "hw_short", "a90"]           # lane changes per minute (lc_rate) were tried and did not help
INPUTS = TERMS + CUES
FIT, VAL, TEST, FRESH, FINAL = range(0, 5), (5, 6), (7, 8, 9), range(10, 15), range(15, 20)
ENV_NAME = {"highway_low": "Highway, light traffic", "highway_medium": "Highway, medium traffic", "jam_jam": "Jam",
            "merge_medium": "Merge", "urban_medium": "Intersection", "roundabout_medium": "Roundabout",
            "weather_medium": "Bad weather", "autobahn_medium": "Autobahn", "india_medium": "Indian arterial",
            "indiajn_medium": "Indian junction"}


def country(scen):
    return "DE" if scen.startswith("autobahn") else "IN" if scen.startswith("india") else "US"


def per_car(d, T=60, min_s=30):
    """per second table -> one row per car: mean terms over the first T moving seconds and the three cues"""
    d = d[d["speed_kmh"] >= 5].sort_values(["vid", "t"]).copy()
    d["k"] = d.groupby("vid").cumcount()
    d = d[d["k"] < T]
    v = (d["speed_kmh"] / 150).clip(upper=1)
    alpha = d["environment"].map(ALPHA).fillna(0.5).to_numpy()
    gap = d["gap_m"].where(d["gap_m"] > 0, 1e9).to_numpy()
    g = np.where(d["gap_m"].isna(), np.nan, closeness(gap, (d["speed_kmh"] / 3.6).to_numpy(), alpha))
    hw = (d["gap_m"] / (d["speed_kmh"] / 3.6)).where(d["gap_m"] > 0)
    lane = d["lane"].where(~d["scenario"].str.startswith("india"))            # no lanes in Indian traffic
    lc = (lane.groupby(d["vid"]).diff().fillna(0) != 0) & lane.notna()
    rel = ((d["speed_kmh"] - d["traffic_kmh"]) / np.maximum(d["traffic_kmh"], 10)).clip(-1, 1)
    d = d.assign(tv=v ** 2, ta=(d["accel"].abs() / 5).clip(upper=1), tg=g, tl=(d["wave_m"].abs() / 1.5).clip(upper=1),
                 rel_p=rel.clip(lower=0), foll=(hw < 3), short=(hw < 1.0), aabs=d["accel"].abs(), lc=lc.astype(float),
                 has_lane=lane.notna())
    c = d.groupby("vid").agg(n=("k", "size"), tv=("tv", "mean"), ta=("ta", "mean"), tg=("tg", "mean"),
                             tl=("tl", "mean"), rel_p=("rel_p", "mean"), foll=("foll", "sum"), short=("short", "sum"),
                             a90=("aabs", lambda x: float(np.quantile(x, 0.9))), lcs=("lc", "sum"),
                             has_lane=("has_lane", "any"), group=("group", "first"),
                             label=("label", "first"), scen=("scenario", "first"), env=("environment", "first"))
    c = c[c["n"] >= min_s]
    c["hw_short"] = (c["short"] / c["foll"].replace(0, np.nan)).fillna(0.0)
    c["lc_rate"] = (60 * c["lcs"] / c["n"]).where(c["has_lane"])
    c["vclass"] = [v.split("/")[-1].split("_")[1] if s.startswith("india") else "car" for v, s in zip(c.index, c["scen"])]
    c["score"] = index_score(c[TERMS].to_numpy())
    return c.drop(columns=["foll", "short", "lcs", "has_lane"])


def load(T):
    parts = []
    for name in ("planted", "planted_de", "planted_in", "planted_fresh"):
        if not os.path.exists(os.path.join(CLEAN, f"{name}.csv.gz")):
            continue
        d = pd.read_csv(os.path.join(CLEAN, f"{name}.csv.gz"), usecols=lambda c: c in COLS)
        if "lane" not in d:                     # planted_de was built before the lane column was kept
            d["lane"] = np.nan
        parts.append(per_car(d[d["label"].isin(["aggressive", "normal", "conservative"])], T=T, min_s=min(30, T)))
    cars = pd.concat(parts)
    cars["y"] = (cars["label"] == "aggressive").astype(int)
    cars["country"] = cars["scen"].map(country)
    return cars


def relative(cars):
    """inputs relative to the local traffic, from unlabelled cars of the fit seeds of the same road"""
    key = cars["scen"] + "|" + cars["vclass"]
    ref = cars[cars["group"].isin(FIT)].groupby(key[cars["group"].isin(FIT)])[INPUTS + ["score"]]
    med, iqr = ref.median(), ref.quantile(0.75) - ref.quantile(0.25)
    iqr = iqr.where(iqr > 0, ref.std())               # an input that is 0 for most cars keeps a scale
    out = cars.copy()
    for c in INPUTS + ["score"]:
        out[c + "_r"] = ((cars[c] - key.map(med[c])) / key.map(iqr[c]).replace(0, np.nan)).fillna(0).clip(-10, 10)
        out[c] = cars[c].fillna(key.map(med[c])).fillna(0)
    return out


def logit_fit(X, y, l2=1e-2, iters=50, rw=None):
    """logistic regression with balanced class weights, Newton steps; rw: optional weight per row"""
    X = np.c_[np.ones(len(X)), X]
    w = np.zeros(X.shape[1])
    sw = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
    if rw is not None:
        sw = sw * rw / rw.mean()
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        grad = X.T @ (sw * (p - y)) / len(y) + l2 * np.r_[0, w[1:]]
        H = (X * (sw * p * (1 - p))[:, None]).T @ X / len(y) + l2 * np.eye(len(w))
        w -= np.linalg.solve(H, grad)
    return w


def logit(w, X):
    return np.c_[np.ones(len(X)), X] @ w


def auc(y, s):
    y, s = np.asarray(y), np.asarray(s, float)
    r = pd.Series(s).rank().to_numpy()
    n1 = y.sum()
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def balanced(y, s, cut):
    p = s > cut
    return float(0.5 * (p[y == 1].mean() + (~p[y == 0]).mean())), float(p[y == 1].mean()), float((~p[y == 0]).mean())


def best_cut(s, y):
    cs = np.unique(np.quantile(s, np.linspace(0.01, 0.99, 197)))
    return float(cs[int(np.argmax([balanced(y, s, c)[0] for c in cs]))])


def evaluate(cars, T):
    rows, weights = [], {}
    us_fit = cars[(cars["country"] == "US") & cars["group"].isin(FIT)]
    R = [c + "_r" for c in INPUTS]
    w_abs = logit_fit(us_fit[INPUTS].to_numpy(), us_fit["y"].to_numpy())
    w_rel = logit_fit(us_fit[R].to_numpy(), us_fit["y"].to_numpy())
    weights[f"T{T} US absolute"] = dict(zip(["bias"] + INPUTS, np.round(w_abs, 4).tolist()))
    weights[f"T{T} US relative"] = dict(zip(["bias"] + INPUTS, np.round(w_rel, 4).tolist()))
    cars = cars.assign(cues_abs=logit(w_abs, cars[INPUTS].to_numpy()), cues_rel=logit(w_rel, cars[R].to_numpy()))
    us_fit = cars[(cars["country"] == "US") & cars["group"].isin(FIT)]
    for scen, g in cars.groupby("scen"):
        local_fit = g[g["group"].isin(FIT)]
        w_loc = w_rel
        if country(scen) != "US":                     # L3: refit on US plus labelled local drivers
            both = pd.concat([us_fit, local_fit])         # both countries carry the same total weight
            rw = np.r_[np.full(len(us_fit), 1.0 / len(us_fit)), np.full(len(local_fit), 1.0 / len(local_fit))]
            w_loc = logit_fit(both[R].to_numpy(), both["y"].to_numpy(), rw=rw)
            weights[f"T{T} refit {scen}"] = dict(zip(["bias"] + INPUTS, np.round(w_loc, 4).tolist()))
        g = g.assign(cues_loc=logit(w_loc, g[R].to_numpy()))
        local_fit = g[g["group"].isin(FIT)]
        variants = [("index", "L0", "score", us_fit), ("index", "L1", "score_r", us_fit),
                    ("index", "L2", "score_r", local_fit),
                    ("index + cues", "L0", "cues_abs", us_fit), ("index + cues", "L1", "cues_rel", us_fit),
                    ("index + cues", "L2", "cues_rel", local_fit), ("index + cues", "L3", "cues_loc", local_fit)]
        for model, level, col, cut_from in variants:
            src = us_fit if cut_from is us_fit else local_fit
            cut = best_cut(src[col].to_numpy(), src["y"].to_numpy())
            for split, seeds in (("validation", VAL), ("test", TEST), ("fresh test", FRESH), ("final test", FINAL)):
                e = g[g["group"].isin(seeds)]
                if not len(e):
                    continue
                y, s = e["y"].to_numpy(), e[col].to_numpy()
                b, tpr, tnr = balanced(y, s, cut)
                rows.append(dict(T=T, scenario=scen, environment=ENV_NAME.get(scen, scen), country=country(scen),
                                 model=model, level=level, split=split, cars=len(e), aggressive=int(y.sum()),
                                 auc=auc(y, s), balanced_acc=b, aggressive_caught=tpr, others_correct=tnr))
    return rows, weights


def main():
    rows, weights = [], {}
    for T in (60, 120):
        cars = relative(load(T))
        r, w = evaluate(cars, T)
        rows += r
        weights.update(w)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(DATA_DIR, "transfer_three_countries.csv"), index=False)
    json.dump(weights, open(os.path.join(DATA_DIR, "transfer_three_countries_weights.json"), "w"), indent=1)
    v = out[out["split"] == "validation"].pivot_table(index="environment", columns=["T", "model", "level"],
                                                       values="balanced_acc").round(3)
    pd.set_option("display.width", 250)
    print("validation, balanced accuracy\n", v.to_string())


if __name__ == "__main__":
    main()
