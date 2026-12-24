"""
Every constant of the index and of AI_opt, varied one at a time and then chosen without looking at the test driver.

    python scripts/constants_audit.py

UAH, the 1,986 windows of data/drivesafe_windows_fixed.csv, every driver held out in turn.
"formula": the four terms with the fixed weights 0.35 / 0.15 / 0.40 / 0.10, only the cut off is fitted (equal errors).
"AI_opt": the logistic regression on the terms, the memory and the four cues, refitted for every value.
nested: for each held out driver the value is chosen on the other five (each of them held out in turn), then tested on
the sixth, so the result of a chosen value is not flattered by the choice.
Outputs data/constants_audit.csv and data/constants_nested.csv
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA_DIR  # noqa: E402
from drivesafe_compare import auc  # noqa: E402

W = np.array([0.35, 0.15, 0.40, 0.10])
NOW = dict(v=150.0, p=2.0, a=5.0, q=1.0, gap=50.0, thw=3.0, alpha=0.5, lane=1.5, over=0.15, close=0.5, brake=0.19,
           push=0.12, tau=300.0, win=60.0, l2=1e-2, memw="final")
TRY = {"v": [100, 120, 130, 150, 180, "limit"], "p": [1, 2, 3, 4], "a": [2, 3.4, 5, 8], "q": [0.5, 1, 2],
       "gap": [30, 50, 75, 100], "thw": [2, 3, 4, 6], "alpha": [0, 0.25, 0.5, 0.75, 1], "lane": [0.6, 0.85, 1.0, 1.5, 2.0],
       "over": [0.0, 0.05, 0.10, 0.15, 0.20, 0.30], "close": [0.4, 0.5, 0.54, 0.7, 0.9, 1.0],
       "brake": [0.10, 0.15, 0.19, 0.25, 0.30, 0.35], "push": [0.08, 0.12, 0.20, 0.30],
       "tau": [60, 150, 300, 600, 1200], "l2": [1e-3, 1e-2, 1e-1], "memw": ["old", "final"]}
ONLY_OPT = {"over", "close", "brake", "push", "tau", "l2", "memw"}


def tables():
    w = pd.read_csv(os.path.join(DATA_DIR, "drivesafe_windows_fixed.csv"))
    u = pd.read_csv(os.path.join(DATA_DIR, "clean", "uah.csv.gz"))
    u = u[u["speed_kmh"] >= 5].sort_values(["vid", "t"])
    trips = {k: {c: g[c].to_numpy(float) for c in ("t", "speed_kmh", "accel", "gap_m", "wave_m", "speed_limit_kmh")}
             for k, g in u.groupby("vid")}
    return w, trips


def inputs(w, trips, c):
    """window means of the four terms, the memory score and the four cues for one set of constants"""
    out = np.full((len(w), 9), np.nan)
    mw = np.array([0.40, 0.10, 0.40, 0.10]) if c["memw"] == "old" else W
    for trip, g in w.groupby("trip"):
        d = trips[trip]
        t, v, a, gap, lat, lim = (d[k] for k in ("t", "speed_kmh", "accel", "gap_m", "wave_m", "speed_limit_kmh"))
        ref = np.where(lim > 0, lim, 120.0) * 1.25 if c["v"] == "limit" else c["v"]
        thw = gap / np.maximum(v / 3.6, 0.5)
        near = np.where(gap <= c["gap"], np.maximum(1 - gap / c["gap"], 0) ** 2, 0.0)
        soon = np.where(thw <= c["thw"], np.maximum(1 - thw / c["thw"], 0) ** 2, 0.0)
        T = np.c_[np.minimum(v / ref, 1) ** c["p"], np.minimum(np.abs(a) / c["a"], 1) ** c["q"],
                  np.where(np.isnan(gap), np.nan, c["alpha"] * near + (1 - c["alpha"]) * soon),
                  np.minimum(np.abs(lat) / c["lane"], 1)]
        k = ~np.isnan(T)
        Z = np.where(k, T, 0.0)
        over = np.where(lim > 0, v > (1 + c["over"]) * lim, np.nan).astype(float)
        close = np.where(np.isnan(thw), 0.0, thw < c["close"])
        for i, end in zip(g.index, g["end"]):
            m = (t > end - c["win"]) & (t <= end)
            past = t <= end
            f = np.exp(-(end - t[past]) / c["tau"])[:, None]
            n = (k[past] * f).sum(0)
            mem = (Z[past] * f).sum(0) / np.maximum(n, 1e-9)
            s = k[m].sum(0)
            o = over[m][~np.isnan(over[m])]
            out[i] = np.r_[np.where(s > 0, Z[m].sum(0) / np.maximum(s, 1), np.nan),
                           100 * (np.where(n > 0, mem, 0) * mw).sum() / max(((n > 0) * mw).sum(), 1e-9),
                           o.mean() if len(o) else np.nan, close[m].mean(), (a[m] < -c["brake"] * 9.81).sum(),
                           (a[m] > c["push"] * 9.81).sum()]
    return out


def fit(X, y, l2, iters=25):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    A = np.c_[np.ones(len(X)), (X - mu) / sd]
    b = np.zeros(A.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(A @ b, -30, 30)))
        b += np.linalg.solve(A.T @ (A * (p * (1 - p))[:, None]) + l2 * len(A) * np.eye(len(b)),
                             A.T @ (y - p) - l2 * len(A) * b)
    return lambda Z: np.c_[np.ones(len(Z)), (Z - mu) / sd] @ b


def cut(s, y):
    """the value at which both kinds of error are equally frequent (as in scripts/ai_opt_robust.py): nothing to choose"""
    c = np.sort(s)[::5]
    return c[int(np.argmin([abs((s[y] > x).mean() - (s[~y] <= x).mean()) for x in c]))]


def held_out(X, y, drv, model, l2, use=None):
    """scores and labels of every driver in use, each predicted by a model that never saw the driver"""
    use = np.ones(len(y), bool) if use is None else use
    s, p = np.full(len(y), np.nan), np.zeros(len(y), bool)
    k = ~np.isnan(X[:, :4])
    plain = 100 * (np.where(k, X[:, :4], 0) * W).sum(1) / (k * W).sum(1)
    Z = np.nan_to_num(X)
    for d in np.unique(drv[use]):
        te, tr = use & (drv == d), use & (drv != d)
        f = (lambda i: plain[i]) if model == "formula" else (lambda i, g=fit(Z[tr], y[tr].astype(float), l2): g(Z[i]))
        s[te] = f(te)
        p[te] = s[te] > cut(f(tr), y[tr])
    return s, p


def bal(p, y):
    return 0.5 * (p[y].mean() + (~p[~y]).mean())


def main():
    w, trips = tables()
    y, drv = (w["label"] == "aggressive").to_numpy(), w["driver"].to_numpy()
    X = {("now", ""): inputs(w, trips, NOW)}
    for name, vals in TRY.items():
        for v in vals:
            X[(name, v)] = X[("now", "")] if v == NOW[name] or name == "l2" else inputs(w, trips, {**NOW, name: v})
    rows, nest = [], []
    for name, vals in TRY.items():
        for model in (["AI_opt"] if name in ONLY_OPT else ["formula", "AI_opt"]):
            l2 = {v: v if name == "l2" else NOW["l2"] for v in vals}
            res = {v: held_out(X[(name, v)], y, drv, model, l2[v]) for v in vals}
            for v in vals:
                rows.append({"constant": name, "model": model, "value": v, "now": v == NOW[name],
                             "balanced_accuracy": bal(res[v][1], y), "auc": auc(res[v][0], y)})
            p, picks = np.zeros(len(y), bool), []
            for d in np.unique(drv):
                inner = drv != d
                best = max(vals, key=lambda v: bal(held_out(X[(name, v)], y, drv, model, l2[v], inner)[1][inner], y[inner]))
                picks.append(best)
                p[drv == d] = held_out(X[(name, best)], y, drv, model, l2[best])[1][drv == d]
            nest.append({"constant": name, "model": model, "now": NOW[name], "ba_now": bal(res[NOW[name]][1], y),
                         "ba_nested": bal(p, y), "chosen_per_driver": " ".join(map(str, picks))})
    r, n = pd.DataFrame(rows), pd.DataFrame(nest)
    r.to_csv(os.path.join(DATA_DIR, "constants_audit.csv"), index=False)
    n.to_csv(os.path.join(DATA_DIR, "constants_nested.csv"), index=False)
    for (c, m), g in r.groupby(["constant", "model"], sort=False):
        print(f"{c:6s}{m:8s}", "  ".join(f"{'*' if o else ''}{v}:{100 * b:.1f}" for v, b, o in
                                          zip(g["value"], g["balanced_accuracy"], g["now"])))
    print(n.round(3).to_string(index=False))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main()
