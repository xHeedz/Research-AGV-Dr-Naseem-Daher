"""
DriveSafe (the UAH app that recorded UAH-DriveSet) against this project's index, on the same UAH trips and windows.

    python scripts/drivesafe_compare.py

1. DriveSafe's scoring, as it appears in the events and scores recorded with UAH (fits, so estimates):
   events: EVENTS_INERTIAL type 1 braking / 2 turning / 3 acceleration, level 1 to 3, matched to RAW_ACCELEROMETERS
   (column 4 = longitudinal axis in g, column 3 = lateral) -> thresholds per level;
   sub-scores: SEMANTIC_FINAL scores against events per km (least squares over the 40 trips);
   aggressive ratio: SEMANTIC_FINAL ratio against the 7 sub-scores (least squares), weight share = |coef| x std;
   overspeeding and car-following: correlation with the share of time over the limit by x% and under h s headway.
2. Head to head, normal vs aggressive (drowsy trips left out), on 60 s windows ending every 10 s (DriveSafe's own
   window, SEMANTIC_ONLINE columns 4 to 14) and on whole trips:
     DriveSafe aggressive ratio, DriveSafe total score (inverted), this project's reference formula and extended formula
     (fixed weights), and three logistic models fitted leave one driver out on: DriveSafe's 7 window sub-scores,
     this project's 8 terms, and both together ("DriveSafe + new signals").
Outputs data/drivesafe_rules.json, data/drivesafe_compare.csv, data/drivesafe_trips.csv
"""
import glob
import json
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from paths import DATA_DIR  # noqa: E402
from datasets.signals import EXT_COLS, add_signals  # noqa: E402
from datasets.windows import TERM_COLS, per_second_terms  # noqa: E402
from model.aggressiveness_model import REF_WEIGHTS, reference_score  # noqa: E402

ROOT = os.path.abspath(os.path.join(DATA_DIR, "..", "..", "28:9:2026", "UAH-DRIVESET-v1"))
SUB = ["acc", "bra", "tur", "weave", "drift", "speed", "follow"]
WIN_S, STEP_S = 60, 10


def trips():
    return sorted(glob.glob(os.path.join(ROOT, "D*", "2015*")))


def label(name):
    return name.split("-")[3].rstrip("12").lower()


def event_thresholds():
    rows = []
    for t in trips():
        ev = os.path.join(t, "EVENTS_INERTIAL.txt")
        if os.path.getsize(ev) == 0:
            continue
        e, a = np.loadtxt(ev, ndmin=2), np.loadtxt(os.path.join(t, "RAW_ACCELEROMETERS.txt"))
        for r in e:
            w = a[(a[:, 0] >= r[0] - 1) & (a[:, 0] <= r[0] + 1)]
            if len(w):
                axis = 6 if int(r[1]) == 2 else 7                     # filtered lateral / longitudinal (g)
                rows.append({"type": {1: "braking", 2: "turning", 3: "acceleration"}[int(r[1])], "level": int(r[2]),
                             "peak_g": float(np.abs(w[:, axis]).max())})
    d = pd.DataFrame(rows)
    q = d.groupby(["type", "level"])["peak_g"].agg(n="size", p05=lambda s: s.quantile(0.05), median="median")
    return {f"{k[0]} level {k[1]}": {c: round(float(v), 3) for c, v in r.items()} for k, r in q.iterrows()}


def final_table():
    rows = []
    for t in trips():
        L = [x.strip() for x in open(os.path.join(t, "SEMANTIC_FINAL.txt"))]
        v = lambda i: float(re.sub(r"[^0-9.\-]", "", L[i - 1]))  # noqa: E731
        name = os.path.basename(t)
        rows.append({"trip": name, "driver": name.split("-")[2], "label": label(name), "km": v(11),
                     **{f"{lv}{p}": v(i) for i, (lv, p) in enumerate([(lv, p) for p in ("acc", "bra", "tur")
                                                                      for lv in ("L", "M", "H")], 35)},
                     "total": v(44), **{f"s_{s}": v(45 + i) for i, s in enumerate(SUB)}, "r_aggr": v(54)})
    return pd.DataFrame(rows)


def fit(X, y):
    A = np.c_[np.ones(len(X)), X]
    b = np.linalg.lstsq(A, y, rcond=None)[0]
    r2 = 1 - ((y - A @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return b, float(r2)


def score_rules(d):
    out = {}
    for p in ("acc", "bra", "tur"):
        X = d[[f"L{p}", f"M{p}", f"H{p}"]].to_numpy() / d["km"].to_numpy()[:, None]
        keep = X.std(axis=0) > 0
        b, r2 = fit(X[:, keep], d[f"s_{p}"].to_numpy())
        out[f"s_{p}"] = {"intercept": round(b[0], 1), "per_km": dict(zip(np.array(["low", "medium", "high"])[keep],
                                                                         np.round(b[1:], 1).tolist())), "r2": round(r2, 3)}
    S = d[[f"s_{s}" for s in SUB]].to_numpy()
    b, r2 = fit(S, d["r_aggr"].to_numpy())
    imp = np.abs(b[1:]) * S.std(axis=0)
    out["aggressive_ratio"] = {"r2": round(r2, 3), "weight_share": dict(zip(SUB, np.round(imp / imp.sum(), 3).tolist()))}
    return out


def speed_follow_rules(d):
    feats = []
    for t in trips():
        gps = np.loadtxt(os.path.join(t, "RAW_GPS.txt"))
        osm = np.loadtxt(os.path.join(t, "PROC_OPENSTREETMAP_DATA.txt"), usecols=(0, 1))
        veh = np.loadtxt(os.path.join(t, "PROC_VEHICLE_DETECTION.txt"))
        sp, lim = np.interp(osm[:, 0], gps[:, 0], gps[:, 1]), osm[:, 1]
        ok = lim > 0
        thw = np.where(veh[:, 1] > 0, veh[:, 2], np.inf)              # column 3: headway (s) to the car ahead
        r = {"trip": os.path.basename(t)}
        r.update({f"over{x}": float(np.mean(sp[ok] > lim[ok] * (1 + x / 100))) for x in (0, 5, 10, 15, 20, 30)})
        r.update({f"thw{h}": float(np.mean(thw < h)) for h in (0.5, 0.8, 1.0, 1.2, 1.5, 2.0)})
        feats.append(r)
    f = d.merge(pd.DataFrame(feats), on="trip")
    out = {}
    for s, pre in (("s_speed", "over"), ("s_follow", "thw")):
        cols = [c for c in f if c.startswith(pre)]
        corr = {c: round(float(np.corrcoef(f[c], f[s])[0, 1]), 3) for c in cols}
        out[s] = {"correlation_by_threshold": corr, "best": min(corr, key=corr.get)}
    return out, f


def auc(score, y):
    y = np.asarray(y, bool)
    r = pd.Series(np.asarray(score, float)).rank().to_numpy()
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def logistic(X, y, Xt, l2=1e-2, iters=200):
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-9
    A, At = np.c_[np.ones(len(X)), (X - mu) / sd], np.c_[np.ones(len(Xt)), (Xt - mu) / sd]
    w = np.zeros(A.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(A @ w, -30, 30)))
        H = A.T @ (A * (p * (1 - p))[:, None]) + l2 * len(A) * np.eye(len(w))
        w += np.linalg.solve(H, A.T @ (y - p) - l2 * len(A) * w)
    return At @ w


def windows():
    """60 s windows ending every 10 s: DriveSafe window scores and this project's terms over the same 60 s"""
    ps = add_signals(per_second_terms(pd.read_csv(os.path.join(DATA_DIR, "clean", "uah.csv.gz"))))
    ext = json.load(open(os.path.join(DATA_DIR, "extended_weights.json")))["weights"]
    rows = []
    for t in trips():
        name = os.path.basename(t)
        if label(name) == "drowsy":
            continue
        on = np.loadtxt(os.path.join(t, "SEMANTIC_ONLINE.txt"))
        p = ps[ps["vid"] == name]
        T = p[TERM_COLS + EXT_COLS].to_numpy()
        tt = p["t"].to_numpy()
        for end in np.arange(WIN_S, on[-1, 0], STEP_S):
            m = (tt > end - WIN_S) & (tt <= end)
            if m.sum() < 0.6 * WIN_S:
                continue
            i = np.abs(on[:, 0] - end).argmin()
            mean = np.nanmean(T[m], axis=0)
            rows.append({"trip": name, "driver": name.split("-")[2], "label": label(name), "end": end,
                         "ds_ratio_aggr": on[i, 13], "ds_total": on[i, 3], **{f"ds_{s}": on[i, 4 + k] for k, s in enumerate(SUB)},
                         "ref_score": float(reference_score(mean[:4], REF_WEIGHTS)),
                         "ext_score": float(reference_score(mean, np.asarray(ext))),
                         **{c: mean[k] for k, c in enumerate(TERM_COLS + EXT_COLS)}})
    return pd.DataFrame(rows)


def compare(w):
    y = (w["label"] == "aggressive").to_numpy()
    ds_cols = [f"ds_{s}" for s in SUB]
    ours = TERM_COLS + EXT_COLS
    res = {"DriveSafe aggressive ratio": auc(w["ds_ratio_aggr"], y), "DriveSafe total score": auc(-w["ds_total"], y),
           "our reference formula": auc(w["ref_score"], y), "our extended formula": auc(w["ext_score"], y)}
    for name, cols in (("fitted: DriveSafe sub-scores", ds_cols), ("fitted: our 8 terms", ours),
                       ("fitted: DriveSafe + new signals", ds_cols + EXT_COLS)):
        s = np.full(len(w), np.nan)
        X = np.nan_to_num(w[cols].to_numpy(float), nan=0.0)
        for drv in w["driver"].unique():
            te = (w["driver"] == drv).to_numpy()
            s[te] = logistic(X[~te], y[~te].astype(float), X[te])
        res[name + " (driver left out)"] = auc(s, y)
    per_driver = {}
    for drv, g in w.groupby("driver"):
        yy = (g["label"] == "aggressive").to_numpy()
        per_driver[drv] = {"DriveSafe": auc(g["ds_ratio_aggr"], yy), "ours": auc(g["ref_score"], yy),
                           "ours extended": auc(g["ext_score"], yy)}
    return res, per_driver


def main():
    d = final_table()
    rules = {"events_g": event_thresholds(), "scores": score_rules(d)}
    sf, f = speed_follow_rules(d)
    rules.update(sf)
    json.dump(rules, open(os.path.join(DATA_DIR, "drivesafe_rules.json"), "w"), indent=2)
    print(json.dumps(rules, indent=1))
    w = windows()
    res, per_driver = compare(w)
    trip = w.groupby("trip").agg(label=("label", "first"), ds=("ds_ratio_aggr", "last"), ref=("ref_score", "mean"),
                                 ext=("ext_score", "mean"))
    yt = (trip["label"] == "aggressive").to_numpy()
    res.update({"TRIP DriveSafe aggressive ratio": auc(trip["ds"], yt), "TRIP our reference formula": auc(trip["ref"], yt),
                "TRIP our extended formula": auc(trip["ext"], yt)})
    out = pd.DataFrame([{"test": k, "auc": v} for k, v in res.items()])
    out.to_csv(os.path.join(DATA_DIR, "drivesafe_compare.csv"), index=False)
    f.to_csv(os.path.join(DATA_DIR, "drivesafe_trips.csv"), index=False)
    w.to_csv(os.path.join(DATA_DIR, "drivesafe_windows.csv"), index=False)
    print(f"{len(w)} windows, {w['trip'].nunique()} trips")
    print(out.round(3).to_string(index=False))
    print(pd.DataFrame(per_driver).T.round(3).to_string())


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main()
