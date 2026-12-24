"""
Are the four signals enough?  Signal study on UAH (question raised 22 Dec 2026).

    python scripts/signal_study.py

Same 60 s windows (data/drivesafe_windows_fixed.csv), same leave one driver out logistic fit and the same rule for the
cut off (chosen on the training drivers, applied to the held out driver) as scripts/ai_opt_ablation.py.

The index uses speed, acceleration, closeness to the car ahead and lane offset. Candidates are the behaviours that
the literature and DriveSafe use and the index leaves out:
    rel_limit   mean excess of speed over the posted limit, (v - limit) / limit clipped to [0, 1]
    o15         share of seconds more than 15% over the limit (DriveSafe)
    v_std       spread of speed inside the window (km/h)
    a90         90th percentile of |a|
    jerk90      90th percentile of |da/dt| between consecutive seconds
    negjerk     share of seconds with da/dt below -1 m/s^3 (large negative jerk, Feng et al. 2017)
    brake       harsh brakes below -0.19 g (DriveSafe)
    accel_ev    harsh accelerations above 0.12 g (DriveSafe)
    lat90       90th percentile of lateral acceleration v * yaw rate, yaw rate from the GPS course (cornering)
    lc          lane changes in the window (UAH lane change list, from the camera)
    h05         share of seconds with headway below 0.5 s (DriveSafe)
    h1          share of following seconds (headway < 3 s) spent below 1 s
    ttc         mean time to collision term of the window
    mem300      the index over the last 5 minutes (memory, not a new signal; listed for comparison)

Outputs data/signal_study.csv (single signals, one added at a time, forward selection with an honest nested check).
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

UAH_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "28:9:2026", "UAH-DRIVESET-v1"))
BASE = ["speed", "accel", "gap", "lane"]
CANDIDATES = ["rel_limit", "o15", "v_std", "a90", "jerk90", "negjerk", "brake", "accel_ev", "lat90", "lc", "h05",
              "h1", "ttc"]
NAMES = {"speed": "speed term", "accel": "acceleration term", "gap": "gap term", "lane": "lane term",
         "rel_limit": "speed over the limit", "o15": "share over 15% of the limit", "v_std": "speed variability",
         "a90": "90th percentile |a|", "jerk90": "jerk, 90th percentile", "negjerk": "large negative jerk",
         "brake": "harsh brakes", "accel_ev": "harsh accelerations", "lat90": "cornering (lateral acceleration)",
         "lc": "lane changes", "h05": "headway below 0.5 s", "h1": "share of following below 1 s",
         "ttc": "time to collision", "mem300": "5 min memory"}


def raw_trip(path):
    """per second course based lateral acceleration and lane change times of one UAH trip"""
    g = pd.read_csv(os.path.join(path, "RAW_GPS.txt"), sep=r"\s+", header=None, engine="python")
    t, v, course = g[0].to_numpy(float), g[1].to_numpy(float) / 3.6, g[7].to_numpy(float)
    ok = (v >= 0) & (course >= 0)
    t, v, course = t[ok], v[ok], course[ok]
    dc = (np.diff(course) + 180.0) % 360.0 - 180.0
    dt = np.diff(t)
    yaw = np.where((dt > 0.2) & (dt < 2.5), np.radians(dc) / np.maximum(dt, 1e-3), np.nan)
    lat = np.abs(v[1:] * yaw)
    lat[(v[1:] < 10 / 3.6) | (lat > 9.81)] = np.nan
    lcp = os.path.join(path, "EVENTS_LIST_LANE_CHANGES.txt")
    lc = np.array([])
    if os.path.exists(lcp) and os.path.getsize(lcp) > 0:
        lc = pd.read_csv(lcp, sep=r"\s+", header=None, engine="python")[0].to_numpy(float)
    return t[1:], lat, lc


def extra(w, u):
    paths = {x["trip"]: x["path"] for x in find_trips(UAH_ROOT)}
    out = []
    for trip, g in w.groupby("trip"):
        d = u[u["vid"] == trip].sort_values("t")
        t, v, a = d["t"].to_numpy(float), d["speed_kmh"].to_numpy(float), d["accel"].to_numpy(float)
        lim = d["speed_limit_kmh"].to_numpy(float)
        dt = np.diff(t)
        jerk = np.r_[np.nan, np.where(dt <= 1.5, np.diff(a) / np.maximum(dt, 1e-3), np.nan)]
        gap = d["gap_m"].to_numpy(float)
        thw = np.where(gap > 0, gap / np.maximum(v / 3.6, 0.5), np.inf)
        tg, lat, lc = raw_trip(paths[trip])
        for i, end in zip(g.index, g["end"]):
            m = (t > end - 60) & (t <= end)
            mg = (tg > end - 60) & (tg <= end)
            follow = m & (thw < 3)
            rl = np.clip((v[m] - lim[m]) / lim[m], 0, 1)[lim[m] > 0]
            r = {"i": i,
                 "rel_limit": rl.mean() if len(rl) else np.nan,
                 "v_std": v[m].std() if m.sum() > 1 else np.nan,
                 "a90": np.quantile(np.abs(a[m]), 0.9) if m.any() else np.nan,
                 "jerk90": np.nanquantile(np.abs(jerk[m]), 0.9) if np.isfinite(jerk[m]).any() else np.nan,
                 "negjerk": np.nanmean(jerk[m] < -1.0) if np.isfinite(jerk[m]).any() else np.nan,
                 "lat90": np.nanquantile(lat[mg], 0.9) if np.isfinite(lat[mg]).any() else np.nan,
                 "lc": float(np.sum((lc > end - 60) & (lc <= end))),
                 "h1": (thw[follow] < 1).mean() if follow.any() else 0.0}
            out.append(r)
    return w.join(pd.DataFrame(out).set_index("i"))


def logit(X, y, Xt, l2=1e-2, iters=25):
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-9
    A, At = np.c_[np.ones(len(X)), (X - mu) / sd], np.c_[np.ones(len(Xt)), (Xt - mu) / sd]
    b = np.zeros(A.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(A @ b, -30, 30)))
        H = A.T @ (A * (p * (1 - p))[:, None]) + l2 * len(A) * np.eye(len(b))
        b += np.linalg.solve(H, A.T @ (y - p) - l2 * len(A) * b)
    return At @ b


def lodo(w, cols, drivers=None):
    """AUC and balanced accuracy, every driver held out in turn, cut off chosen on the training drivers"""
    drivers = list(w["driver"].unique()) if drivers is None else drivers
    y = (w["label"] == "aggressive").to_numpy()
    X = np.nan_to_num(w[cols].to_numpy(float))
    s, pred, used = np.zeros(len(w)), np.zeros(len(w), bool), np.zeros(len(w), bool)
    for d in drivers:
        te = (w["driver"] == d).to_numpy()
        tr = ~te
        s[te] = logit(X[tr], y[tr].astype(float), X[te])
        st = logit(X[tr], y[tr].astype(float), X[tr])
        yt = y[tr]
        cand = np.quantile(st, np.linspace(0.02, 0.98, 49))
        ba = [0.5 * ((st[yt] > c).mean() + (st[~yt] <= c).mean()) for c in cand]
        pred[te] = s[te] > cand[int(np.argmax(ba))]
        used |= te
    yy, pp = y[used], pred[used]
    return auc(s[used], yy), 0.5 * (pp[yy].mean() + (~pp[~yy]).mean())


def forward(w, start, pool, steps=4):
    cur, path = list(start), []
    for _ in range(steps):
        best = max(pool, key=lambda c: lodo(w, cur + [c])[1]) if pool else None
        if best is None:
            break
        cur.append(best)
        pool = [c for c in pool if c != best]
        path.append((best,) + lodo(w, cur))
    return path


def nested(w, start, pool, steps=2):
    """honest check: the signals are chosen on five drivers and tested on the sixth"""
    y = (w["label"] == "aggressive").to_numpy()
    s, pred, picks = np.zeros(len(w)), np.zeros(len(w), bool), []
    for d in w["driver"].unique():
        te = (w["driver"] == d).to_numpy()
        inner = w[~te]
        cur, p = list(start), list(pool)
        for _ in range(steps):
            best = max(p, key=lambda c: lodo(inner, cur + [c])[1])
            if lodo(inner, cur + [best])[1] <= lodo(inner, cur)[1] + 0.005:
                break
            cur.append(best)
            p.remove(best)
        picks.append((d, [c for c in cur if c not in start]))
        X = np.nan_to_num(w[cur].to_numpy(float))
        s[te] = logit(X[~te], y[~te].astype(float), X[te])
        st = logit(X[~te], y[~te].astype(float), X[~te])
        yt = y[~te]
        cand = np.quantile(st, np.linspace(0.02, 0.98, 49))
        ba = [0.5 * ((st[yt] > c).mean() + (st[~yt] <= c).mean()) for c in cand]
        pred[te] = s[te] > cand[int(np.argmax(ba))]
    return auc(s, y), 0.5 * (pred[y].mean() + (~pred[~y]).mean()), picks


def main():
    w0 = pd.read_csv(os.path.join(DATA_DIR, "drivesafe_windows_fixed.csv"))
    clean = pd.read_csv(os.path.join(DATA_DIR, "clean", "uah.csv.gz"))
    u = per_second_terms(clean)
    w = features(w0, u, 2)
    w = extra(w, u)
    w["ttc"] = w0["t_ttc"]
    y = (w["label"] == "aggressive").to_numpy()
    rows = []

    def add(kind, name, a, b, extra_cols=""):
        rows.append({"kind": kind, "variant": name, "AUC": round(a, 4), "balanced_accuracy": round(b, 4),
                     "added": extra_cols})
        print(rows[-1], flush=True)

    print("windows", len(w), "drivers", w["driver"].nunique(), "aggressive share", round(y.mean(), 3))
    for c in BASE + CANDIDATES + ["mem300"]:
        x = np.nan_to_num(w[c].to_numpy(float))
        add("single", NAMES[c], auc(x, y), np.nan, c)
    for start, tag in ((BASE, "four terms"), (BASE + ["mem300"], "four terms + memory")):
        a0, b0 = lodo(w, start)
        add("base", tag, a0, b0)
        for c in CANDIDATES:
            a, b = lodo(w, start + [c])
            add("add one to " + tag, NAMES[c], a, b, c)
        for c, a, b in forward(w, start, list(CANDIDATES), steps=4):
            add("forward from " + tag, "+ " + NAMES[c], a, b, c)
        a, b, picks = nested(w, start, list(CANDIDATES), steps=2)
        add("nested from " + tag, "signals chosen on 5 drivers, tested on the 6th", a, b,
            "; ".join(f"{d}: {'+'.join(p) or 'none'}" for d, p in picks))
    for c in CANDIDATES + BASE:
        a, b = lodo(w, [x for x in BASE + ["mem300"] + CANDIDATES if x != c])
        add("all signals, drop one", "without " + NAMES[c], a, b, c)
    a, b = lodo(w, BASE + ["mem300"] + CANDIDATES)
    add("all signals", "four terms + memory + all 13 candidates", a, b)
    pd.DataFrame(rows).to_csv(os.path.join(DATA_DIR, "signal_study.csv"), index=False)
    w[["trip", "driver", "label", "end"] + BASE + CANDIDATES + ["mem300"]].to_csv(
        os.path.join(DATA_DIR, "signal_study_windows.csv"), index=False)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main()
