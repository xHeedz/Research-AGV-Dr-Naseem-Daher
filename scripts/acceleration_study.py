"""
Which form of acceleration belongs in the index, and what does ignoring its sign lose?  (Dr. Daher, 23 Dec 2026)

    python scripts/acceleration_study.py

UAH, 60 s windows of data/drivesafe_windows_fixed.csv, every driver held out in turn. Each form replaces the
acceleration term of the index (the speed, gap and lane terms stay), the four or five weights are refitted on the
training drivers by the logistic regression of scripts/signal_study.py. Cut off: equal errors on the training drivers.
    abs        mean |a| / 5 (the index)
    square     mean (|a| / 5)^2
    root       mean sqrt(|a| / 5)
    rms        square root of the mean of a^2
    pos        mean of a where the car speeds up, 0 otherwise
    neg        mean of -a where the car slows down, 0 otherwise
    pos, neg   both, each with its own weight (the sign is kept)
    p90        90th percentile of |a|
    va_pos     mean of v a over the seconds with a > 0.1 m/s^2, 0 otherwise (power per mass, W/kg)
    va95       95th percentile of v a over the seconds with a > 0.1 m/s^2, over the limit of the EU real driving
               emission test for the mean speed (0.136 v + 14.44 W/kg to 74.6 km/h, 0.0742 v + 18.966 above):
               above 1 the trip counts as too dynamic (Regulation (EU) 2016/646)
    total      mean of sqrt(a^2 + lateral^2), lateral = speed x yaw rate from the GPS course (friction circle)
    lateral    |a| and the lateral acceleration, each with its own weight
Intervals: whole trips resampled 2,000 times, difference to "abs". Output data/acceleration_study.csv
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA_DIR  # noqa: E402
from datasets.windows import per_second_terms  # noqa: E402
from datasets.uah import find_trips  # noqa: E402
from drivesafe_compare import auc  # noqa: E402
from ai_opt_ablation import features  # noqa: E402
from constants_audit import cut  # noqa: E402
from signal_study import UAH_ROOT, logit, raw_trip  # noqa: E402

FORMS = {"abs": ["abs"], "square": ["square"], "root": ["root"], "rms": ["rms"], "pos": ["pos"], "neg": ["neg"],
         "pos, neg": ["pos", "neg"], "p90": ["p90"], "va_pos": ["va_pos"], "va95": ["va95"], "total": ["total"],
         "lateral": ["abs", "lat"], "none": []}
REST = ["speed", "gap", "lane"]


def rde_limit(kmh):
    return np.where(kmh <= 74.6, 0.136 * kmh + 14.44, 0.0742 * kmh + 18.966)


def forms(w, u):
    paths = {x["trip"]: x["path"] for x in find_trips(UAH_ROOT)}
    out = []
    for trip, g in w.groupby("trip"):
        d = u[u["vid"] == trip].sort_values("t")
        t, v, a = d["t"].to_numpy(float), d["speed_kmh"].to_numpy(float), d["accel"].to_numpy(float)
        tg, lat, _ = raw_trip(paths[trip])
        lat = np.interp(t, tg[np.isfinite(lat)], lat[np.isfinite(lat)])
        for i, end in zip(g.index, g["end"]):
            m = (t > end - 60) & (t <= end)
            x, vv, y = a[m], v[m], lat[m]
            n = np.minimum(np.abs(x) / 5, 1)
            up = x > 0.1
            va = vv / 3.6 * x
            out.append({"i": i, "abs": n.mean(), "square": (n ** 2).mean(), "root": np.sqrt(n).mean(),
                        "rms": np.sqrt((x ** 2).mean()), "pos": np.maximum(x, 0).mean(), "neg": np.maximum(-x, 0).mean(),
                        "p90": np.quantile(np.abs(x), 0.9), "va_pos": np.where(up, va, 0).mean(),
                        "va95": (np.quantile(va[up], 0.95) if up.any() else 0.0) / float(rde_limit(vv.mean())),
                        "total": np.hypot(x, y).mean(), "lat": y.mean()})
    return w.join(pd.DataFrame(out).set_index("i"))


def held_out(w, cols, y):
    X, s, p = np.nan_to_num(w[cols].to_numpy(float)), np.zeros(len(w)), np.zeros(len(w), bool)
    for d in w["driver"].unique():
        te = (w["driver"] == d).to_numpy()
        st = logit(X[~te], y[~te].astype(float), X[~te])
        s[te] = logit(X[~te], y[~te].astype(float), X[te])
        p[te] = s[te] > cut(st, y[~te])
    return s, p


def bal(p, y):
    return 0.5 * (p[y].mean() + (~p[~y]).mean())


def main():
    w = pd.read_csv(os.path.join(DATA_DIR, "drivesafe_windows_fixed.csv"))
    u = per_second_terms(pd.read_csv(os.path.join(DATA_DIR, "clean", "uah.csv.gz")))
    w = forms(features(w, u, 2).reset_index(drop=True), u)
    y = (w["label"] == "aggressive").to_numpy()
    res = {k: held_out(w, REST + c, y) for k, c in FORMS.items()}
    trips = w["trip"].to_numpy()
    where = {t: np.flatnonzero(trips == t) for t in np.unique(trips)}
    names = [np.unique(trips[y]), np.unique(trips[~y])]
    rng = np.random.default_rng(0)
    boot = {k: [] for k in FORMS}
    for _ in range(2000):
        ix = np.concatenate([where[t] for c in names for t in rng.choice(c, len(c))])
        for k in FORMS:
            boot[k].append(bal(res[k][1][ix], y[ix]))
    rows = []
    for k, c in FORMS.items():
        d = np.array(boot[k]) - np.array(boot["abs"])
        rows.append({"form": k, "auc_alone": auc(w[c[0]], y) if len(c) == 1 else np.nan,
                     "auc_index": auc(res[k][0], y), "balanced_accuracy": bal(res[k][1], y),
                     "minus_abs": bal(res[k][1], y) - bal(res["abs"][1], y), "low": np.percentile(d, 2.5),
                     "high": np.percentile(d, 97.5)})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(DATA_DIR, "acceleration_study.csv"), index=False)
    print(out.round(3).to_string(index=False))
    X = w[REST + ["pos", "neg"]].to_numpy(float)
    X = np.nan_to_num((X - np.nanmean(X, 0)) / np.nanstd(X, 0))
    probe = np.vstack([np.zeros(5), np.eye(5)])
    b = logit(X, y.astype(float), probe)
    print("standardised weights, all drivers:", dict(zip(REST + ["pos", "neg"], np.round(b[1:] - b[0], 2))))
    print("per driver AUC alone:", {c: {d: round(auc(g[c], (g["label"] == "aggressive").to_numpy()), 2)
                                        for d, g in w.groupby("driver")} for c in ("abs", "pos", "neg", "va95")})
    print("share of windows above the EU limit:", w.assign(o=w["va95"] > 1).groupby("label")["o"].mean().round(3).to_dict())


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main()
