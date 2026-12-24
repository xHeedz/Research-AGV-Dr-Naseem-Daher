"""
AI_opt against DriveSafe without two choices that were never stated: how the cut off is searched, and a memory that
counted unseen signals as zero.

    python scripts/ai_opt_robust.py

scripts/ai_opt_confidence.py searches the cut off among 49 quantiles of the training scores. The balanced accuracy of
AI_opt moves by up to two points with the number of quantiles, the AUC does not. Its memory (scripts/ai_opt_ablation.py)
gives a signal that has not been seen since the start of the trip the value 0 instead of leaving it out, and uses the
weights 0.40 / 0.10 / 0.40 / 0.10 instead of the final 0.35 / 0.15 / 0.40 / 0.10.
Here every method gets six rules for the cut off, always from the training drivers. "equal errors", the value at which
both kinds of error are equally frequent on the training drivers, has no search grid and is used for the intervals
(whole trips resampled 2,000 times). Outputs data/ai_opt_robust.csv, data/ai_opt_robust_intervals.csv
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA_DIR  # noqa: E402
from ai_opt_ablation import features  # noqa: E402
from constants_audit import NOW, W, bal, fit, inputs, tables  # noqa: E402
from datasets.windows import per_second_terms  # noqa: E402
from drivesafe_compare import auc  # noqa: E402

COLS = ["speed", "accel", "gap", "lane", "mem300", "o15", "h05", "brake", "accel_ev"]


def grid(n):
    def rule(s, y):
        c = np.quantile(s, np.linspace(0.02, 0.98, n))
        return c[int(np.argmax([(s[y] > x).mean() + (s[~y] <= x).mean() for x in c]))]
    return rule


def every(s, y):
    o = np.argsort(s)
    b = 1 - np.cumsum(y[o]) / y.sum() + np.cumsum(~y[o]) / (~y).sum()
    i = int(np.argmax(b[:-1]))
    return (s[o][i] + s[o][i + 1]) / 2


def equal(s, y):
    c = np.sort(s)[::5]
    return c[int(np.argmin([abs((s[y] > x).mean() - (s[~y] <= x).mean()) for x in c]))]


RULES = {"25 values": grid(25), "49 values (used so far)": grid(49), "99 values": grid(99), "197 values": grid(197),
         "every value": every, "equal errors": equal}


def main():
    w, trips = tables()
    y, drv = (w["label"] == "aggressive").to_numpy(), w["driver"].to_numpy()
    old = features(w.copy(), per_second_terms(pd.read_csv(os.path.join(DATA_DIR, "clean", "uah.csv.gz"))), 2)[COLS].to_numpy(float)
    new = inputs(w, trips, {**NOW, "memw": "final"})
    k = ~np.isnan(old[:, :4])
    plain = 100 * (np.where(k, old[:, :4], 0) * W).sum(1) / (k * W).sum(1)
    models = {"AI_opt as reported": old, "AI_opt, memory corrected": new, "AI_opt, no memory": np.delete(new, 4, 1),
              "plain formula": plain, "DriveSafe, last minute": w["win_aggr"].to_numpy(float),
              "DriveSafe, trip so far": w["ds_ratio_aggr"].to_numpy(float)}
    pred, score, rows = {}, {}, []
    for name, X in models.items():
        r = {"model": name}
        p, s = {q: np.zeros(len(y), bool) for q in RULES}, np.zeros(len(y))
        for d in np.unique(drv):
            te = drv == d
            f = fit(np.nan_to_num(X)[~te], y[~te].astype(float), 1e-2) if X.ndim == 2 else None
            a, b = (f(np.nan_to_num(X)[~te]), f(np.nan_to_num(X)[te])) if f else (X[~te], X[te])
            s[te] = b
            for q, rule in RULES.items():
                p[q][te] = b > rule(a, y[~te])
        r.update({q: bal(p[q], y) for q in RULES}, auc=auc(s, y))
        pred[name], score[name] = p["equal errors"], s
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(DATA_DIR, "ai_opt_robust.csv"), index=False)
    print((out.set_index("model") * 100).round(1).to_string())
    t = w["trip"].to_numpy()
    where = {k: np.flatnonzero(t == k) for k in np.unique(t)}
    names, rng = [np.unique(t[y]), np.unique(t[~y])], np.random.default_rng(0)
    B, A = {k: [] for k in models}, {k: [] for k in models}
    for _ in range(2000):
        ix = np.concatenate([where[k] for c in names for k in rng.choice(c, len(c))])
        for k in models:
            B[k].append(bal(pred[k][ix], y[ix]))
            A[k].append(auc(score[k][ix], y[ix]))
    q = lambda x: np.percentile(x, [2.5, 97.5])  # noqa: E731
    rows = [{"model": k, "balanced_accuracy": bal(pred[k], y), "low": q(B[k])[0], "high": q(B[k])[1], "auc": auc(score[k], y),
             "auc_low": q(A[k])[0], "auc_high": q(A[k])[1]} for k in models]
    m, d = "AI_opt, memory corrected", "DriveSafe, last minute"
    x, z = np.array(B[m]) - np.array(B[d]), np.array(A[m]) - np.array(A[d])
    rows.append({"model": f"{m} minus {d}", "balanced_accuracy": rows[1]["balanced_accuracy"] - rows[4]["balanced_accuracy"],
                 "low": q(x)[0], "high": q(x)[1], "auc": rows[1]["auc"] - rows[4]["auc"], "auc_low": q(z)[0], "auc_high": q(z)[1]})
    i = pd.DataFrame(rows)
    i.to_csv(os.path.join(DATA_DIR, "ai_opt_robust_intervals.csv"), index=False)
    print(i.round(3).to_string(index=False))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main()
