"""
The index with the two missing behaviours added: time over the limit and jerk (23 Dec 2026).

    python scripts/extended_index.py

The signal study (scripts/signal_study.py) showed that the four terms rank drivers well but label them at 80.1%, and
that time over the limit and jerk are the two signals that add the most. Here both become terms of the index itself:

    AI+ = 100 (w_v v^2 + w_a a + w_g g^2 + w_l l + w_o o + w_j j)

    v, a, g, l   the four index terms over the last 60 s, as in the four term index (speed / 150 km/h, |a| / 5 m/s2,
                 closeness to the car ahead, lane offset / 1.5 m)
    o            share of the 60 s spent more than 15% over the posted limit (0 to 1)
    j            90th percentile of |da/dt| between consecutive seconds, / 1 m/s3, clipped to 1 (UAH maximum 0.58)

Weights: logistic fit on the scaled terms with every weight kept at 0 or above, then divided by their sum, so the
index stays a weighted sum from 0 to 100 like the four term index. Test: every UAH driver held out in turn, weights
and cut off fitted on the other five (cut off = best balanced accuracy on the five), the same rule as AI_opt.
Interval of the gain: 2000 resamples of whole trips, as in scripts/ai_opt_confidence.py.
Also: AI_opt with jerk added as a fifth cue (AI_opt already contains time over 15% of the limit).

Windows and terms: data/signal_study_windows.csv (written by scripts/signal_study.py, same 60 s windows as AI_opt).
Outputs data/extended_index.csv and data/extended_index_weights.json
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
from drivesafe_compare import auc, logistic  # noqa: E402

FOUR = ["speed", "accel", "gap", "lane"]
SIX = FOUR + ["o15", "jhat"]
AI_OPT = FOUR + ["mem300", "o15", "h05", "brake", "accel_ev"]
SLIDE_W = np.array([0.35, 0.15, 0.40, 0.10])


def best_cut(s, y):
    c = np.quantile(s, np.linspace(0.02, 0.98, 49))
    return c[int(np.argmax([0.5 * ((s[y] > x).mean() + (s[~y] <= x).mean()) for x in c]))]


def bal(p, y):
    return 0.5 * (p[y].mean() + (~p[~y]).mean())


def nonneg_weights(X, y, l2=1e-3, iters=100):
    """logistic fit on the unscaled terms, weights >= 0 (a term with a negative weight is dropped and the fit
    repeated); returns the weights divided by their sum"""
    active = list(range(X.shape[1]))
    while True:
        A = np.c_[np.ones(len(X)), X[:, active]]
        b = np.zeros(A.shape[1])
        for _ in range(iters):
            p = 1 / (1 + np.exp(-np.clip(A @ b, -30, 30)))
            H = A.T @ (A * (p * (1 - p))[:, None]) + l2 * len(A) * np.eye(len(b))
            H[0, 0] -= l2 * len(A)
            g = A.T @ (y - p) - l2 * len(A) * np.r_[0.0, b[1:]]
            b += np.linalg.solve(H + 1e-9 * np.eye(len(b)), g)
        coef = b[1:]
        if (coef >= 0).all():
            w = np.zeros(X.shape[1])
            w[active] = coef
            return w / w.sum()
        active = [a for a, c in zip(active, coef) if c >= 0]


def index_of(X, w):
    return 100 * X @ w


def held_out(w_tab, cols, kind):
    """score and label of every window, its driver held out; kind: 'index' (weighted sum, weights >= 0, refit per
    driver), 'fixed' (the slide weights of the four term index), 'logistic' (as AI_opt)"""
    y = (w_tab["label"] == "aggressive").to_numpy()
    X = np.nan_to_num(w_tab[cols].to_numpy(float))
    s, pred, weights = np.zeros(len(w_tab)), np.zeros(len(w_tab), bool), []
    for d in sorted(w_tab["driver"].unique()):
        te = (w_tab["driver"] == d).to_numpy()
        if kind == "index":
            wt = nonneg_weights(X[~te], y[~te].astype(float))
            weights.append(wt)
            s_tr, s[te] = index_of(X[~te], wt), index_of(X[te], wt)
        elif kind == "fixed":
            T = w_tab[cols].to_numpy(float)
            k = ~np.isnan(T)
            full = 100 * (np.where(k, T, 0) * SLIDE_W).sum(1) / (k * SLIDE_W).sum(1)
            s_tr, s[te] = full[~te], full[te]
        else:
            s_tr = logistic(X[~te], y[~te].astype(float), X[~te])
            s[te] = logistic(X[~te], y[~te].astype(float), X[te])
        pred[te] = s[te] > best_cut(s_tr, y[~te])
    return s, pred, y, weights


def main():
    w = pd.read_csv(os.path.join(DATA_DIR, "signal_study_windows.csv"))
    w["jhat"] = (w["jerk90"] / 1.0).clip(upper=1.0)
    runs = {"four term index, slide weights": (FOUR, "fixed"),
            "four term index, weights refit": (FOUR, "index"),
            "six term index (+ time over the limit, + jerk)": (SIX, "index"),
            "five terms: four + time over the limit": (FOUR + ["o15"], "index"),
            "five terms: four + jerk": (FOUR + ["jhat"], "index"),
            "AI_opt": (AI_OPT, "logistic"),
            "AI_opt + jerk": (AI_OPT + ["jhat"], "logistic")}
    out, rows = {}, []
    for name, (cols, kind) in runs.items():
        s, p, y, ws = held_out(w, cols, kind)
        out[name] = (s, p)
        rows.append({"model": name, "balanced_accuracy": bal(p, y), "AUC": auc(s, y),
                     "caught": p[y].mean(), "normal_left_alone": (~p[~y]).mean()})
        if ws:
            rows[-1]["weights_per_fold_min_max"] = "; ".join(
                f"{c} {np.min([x[i] for x in ws]):.2f}-{np.max([x[i] for x in ws]):.2f}" for i, c in enumerate(cols))
    trips = w["trip"].to_numpy()
    names = {c: np.unique(trips[y == c]) for c in (True, False)}
    where = {t: np.flatnonzero(trips == t) for t in np.unique(trips)}
    rng = np.random.default_rng(0)
    pairs = [("six term index (+ time over the limit, + jerk)", "four term index, weights refit"),
             ("six term index (+ time over the limit, + jerk)", "four term index, slide weights"),
             ("AI_opt + jerk", "AI_opt")]
    diffs = {pr: [] for pr in pairs}
    for _ in range(2000):
        ix = np.concatenate([where[t] for c in names for t in rng.choice(names[c], len(names[c]))])
        for a, b in pairs:
            diffs[(a, b)].append(bal(out[a][1][ix], y[ix]) - bal(out[b][1][ix], y[ix]))
    for (a, b), d in diffs.items():
        d = np.array(d)
        rows.append({"model": f"{a} minus {b}", "balanced_accuracy": bal(out[a][1], y) - bal(out[b][1], y),
                     "ba_low": np.percentile(d, 2.5), "ba_high": np.percentile(d, 97.5),
                     "share_of_resamples_above_0": (d > 0).mean()})
    X = np.nan_to_num(w[SIX].to_numpy(float))
    wt = nonneg_weights(X, y.astype(float))
    s_all = index_of(X, wt)
    cut = best_cut(s_all, y)
    final = {"terms": ["speed^2", "acceleration", "closeness^2", "lane offset", "share over 15% of the limit",
                       "jerk 90th percentile / 1 m/s3"],
             "weights": [round(float(x), 4) for x in wt], "cut_off_all_six_drivers": round(float(cut), 2),
             "mean_index_aggressive": round(float(s_all[y].mean()), 2),
             "mean_index_normal": round(float(s_all[~y].mean()), 2)}
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(DATA_DIR, "extended_index.csv"), index=False)
    json.dump(final, open(os.path.join(DATA_DIR, "extended_index_weights.json"), "w"), indent=2)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 120)
    print(r.round(4).to_string())
    print(json.dumps(final, indent=2))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main()
