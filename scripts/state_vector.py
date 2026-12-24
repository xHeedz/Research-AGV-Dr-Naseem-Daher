"""
Does a vector say more than the score?  (Dr. Daher, 23 Dec 2026)   python scripts/state_vector.py

UAH, 60 s windows every 10 s of all 40 trips, every driver held out in turn, model/driver_state.py for every window.
1 aggressive or normal from: the score alone, the points of the four signals, points and behaviours (the vector)
2 each behaviour against the DriveSafe sub-score for the same behaviour and minute (computed by another program)
3 three states: normal, drowsy, aggressive
4 pairs of windows with the same score and different reasons
Outputs data/state_vector_windows.csv, data/state_vector.csv, data/state_vector_model.json (the probability of
model/driver_state.py, fitted on all six drivers; every accuracy printed here is with the driver held out)
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA_DIR  # noqa: E402
from drivesafe_compare import ROOT, auc  # noqa: E402
from constants_audit import bal, fit  # noqa: E402
from model.driver_state import BEHAVIOURS, PARTS, describe  # noqa: E402

DS = {"ds_acc": 16, "ds_bra": 17, "ds_weave": 19, "ds_drift": 20, "ds_speed": 21, "ds_follow": 22}     # last minute


def windows():
    u = pd.read_csv(os.path.join(DATA_DIR, "clean", "uah.csv.gz"))
    u = u[u["speed_kmh"] >= 5].sort_values(["vid", "t"])
    rows = []
    for vid, g in u.groupby("vid"):
        on = np.loadtxt(os.path.join(ROOT, g["group"].iloc[0], vid, "SEMANTIC_ONLINE.txt"))
        t = g["t"].to_numpy()
        c = [g[k].to_numpy(float) for k in ("speed_kmh", "accel", "gap_m", "wave_m", "speed_limit_kmh")]
        for end in np.arange(60, on[-1, 0], 10):
            m = (t > end - 60) & (t <= end)
            if m.sum() < 36:
                continue
            s = describe(*[x[m] for x in c], environment=g["environment"].iloc[0])
            r = on[np.abs(on[:, 0] - end).argmin()]
            rows.append({"trip": vid, "driver": g["group"].iloc[0], "label": g["label"].iloc[0], "end": end, "score": s.score,
                         **{f"p_{k}": s.points[k] for k in PARTS}, **{f"b_{k}": s.behaviours[k] for k in BEHAVIOURS},
                         "known_gap": s.known["gap"], "cause": s.main_cause, **{k: r[i] for k, i in DS.items()}})
    return pd.DataFrame(rows)


def equal(s, y):
    c = np.sort(s)[::3]
    return c[int(np.argmin([abs((s[y] > x).mean() - (s[~y] <= x).mean()) for x in c]))]


def lodo(X, y, drv):
    s, p = np.zeros(len(y)), np.zeros(len(y), bool)
    for d in np.unique(drv):
        te = drv == d
        f = fit(X[~te], y[~te].astype(float), 1e-2)
        s[te] = f(X[te])
        p[te] = s[te] > equal(f(X[~te]), y[~te])
    return s, p


def main():
    w = windows()
    w.to_csv(os.path.join(DATA_DIR, "state_vector_windows.csv"), index=False)
    P, B = [f"p_{k}" for k in PARTS], [f"b_{k}" for k in BEHAVIOURS]
    a = w[w["label"] != "drowsy"].reset_index(drop=True)
    y, drv = (a["label"] == "aggressive").to_numpy(), a["driver"].to_numpy()
    rows = []
    for name, cols in (("score alone", ["score"]), ("points of the four signals", P), ("four behaviours", B),
                       ("vector: points and behaviours", P + B + ["known_gap"])):
        s, p = lodo(np.nan_to_num(a[cols].to_numpy(float)), y, drv)
        rows.append({"input": name, "numbers": len(cols), "balanced_accuracy": bal(p, y), "auc": auc(s, y)})
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(DATA_DIR, "state_vector.csv"), index=False)
    X = np.nan_to_num(a[P + B + ["known_gap"]].to_numpy(float)) / np.r_[np.full(4, 100.0), np.ones(5)]
    f = fit(X, y.astype(float), 1e-2)
    b0 = float(f(np.zeros((1, 9)))[0])
    json.dump({"inputs": P + B + ["known_gap"], "bias": b0, "weights": (f(np.eye(9)) - b0).tolist()},
              open(os.path.join(DATA_DIR, "state_vector_model.json"), "w"), indent=1)
    print(r.round(3).to_string(index=False))
    print("\nrank correlation with DriveSafe's own sub-score of the same minute (its scores fall when driving is worse):")
    for b, d in (("b_tailgating", "ds_follow"), ("b_speeding", "ds_speed"), ("b_harsh", "ds_acc"), ("b_harsh", "ds_bra"),
                 ("b_weaving", "ds_weave"), ("b_weaving", "ds_drift")):
        m = w[b].notna()
        print(f"  {b[2:]:11s}{d[3:]:7s}", {q: round(float(np.corrcoef(w.loc[m, b].rank(), (100 - w.loc[m, q]).rank())[0, 1]), 2)
                                            for q in (d, "ds_speed", "ds_follow") if w.loc[m, q].std() > 0})
    C, L = np.nan_to_num(w[P + B + ["known_gap"]].to_numpy(float)), ["normal", "drowsy", "aggressive"]
    dr, out = w["driver"].to_numpy(), {}
    for nm, X in (("score alone", w[["score"]].to_numpy()), ("vector", C)):
        S = np.column_stack([np.concatenate([[0]] * 0 + [np.zeros(len(w))]) for _ in L])
        for d in np.unique(dr):
            te = dr == d
            for j, c in enumerate(L):
                yy = (w["label"] == c).to_numpy()
                f = fit(X[~te], yy[~te].astype(float), 1e-2)
                S[te, j] = f(X[te]) - equal(f(X[~te]), yy[~te])
        pred = np.array(L)[S.argmax(1)]
        out[nm] = {c: round(float((pred[w["label"] == c] == c).mean()), 2) for c in L}
        print(f"\nthree states from the {nm}: share right", out[nm], "mean", round(np.mean(list(out[nm].values())), 3))
    g = a[(a["score"].between(37.5, 38.5)) & (a["known_gap"] > 0.4)]
    for q in ("b_speeding", "b_tailgating"):
        print("\nscore about 38, most", q[2:], g.sort_values(q).iloc[-1][["driver", "label", "score"] + P + B].to_dict())


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main()
