"""
Numbers of the final report that scripts/paper_numbers.py does not hold, with the same rule: cut off at equal errors on
the training drivers, signals never seen left out.

    python scripts/report_numbers.py

Outputs data/report_drivers.csv   balanced accuracy of AI_opt, with and without memory, for each held out driver
        data/report_weights.csv   weights of AI_opt per standard deviation, all drivers and range over the six fits
        data/report_noise.csv     AI_opt and the plain formula with sensor noise (levels of scripts/ai_opt_noise.py)
        data/report_differences.csv   AI_opt against DriveSafe, 95% intervals from 2,000 resamples of whole trips
        data/report_signed.csv    acceleration term as |a|, a with its sign, a squared, and left out, fixed weights
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA_DIR  # noqa: E402
from ai_opt_noise import LEVELS  # noqa: E402
from ai_opt_robust import equal  # noqa: E402
from constants_audit import NOW, bal, fit, held_out, inputs, tables  # noqa: E402
from drivesafe_compare import auc  # noqa: E402

NAMES = ["speed", "acceleration", "gap", "lane", "memory", "over 15%", "headway < 0.5 s", "harsh brakes", "harsh accelerations"]


def save(rows, name):
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(DATA_DIR, name), index=False)
    print(d.round(3).to_string(index=False), "\n")


def main():
    w, trips = tables()
    y, drv = (w["label"] == "aggressive").to_numpy(), w["driver"].to_numpy()
    X = inputs(w, trips, NOW)
    p, q = held_out(X, y, drv, "AI_opt", 1e-2)[1], held_out(np.delete(X, 4, 1), y, drv, "AI_opt", 1e-2)[1]
    save([{"driver": d, "AI_opt": bal(p[drv == d], y[drv == d]), "without_memory": bal(q[drv == d], y[drv == d])} for d in np.unique(drv)],
         "report_drivers.csv")
    pred = {"AI_opt": p, "AI_opt without memory": q}
    for name, col in (("DriveSafe last minute", "win_aggr"), ("DriveSafe trip so far", "ds_ratio_aggr")):
        s, r = w[col].to_numpy(float), np.zeros(len(y), bool)
        for d in np.unique(drv):
            r[drv == d] = s[drv == d] > equal(s[drv != d], y[drv != d])
        pred[name] = r
    t, rng = w["trip"].to_numpy(), np.random.default_rng(0)
    where, names = {k: np.flatnonzero(t == k) for k in np.unique(t)}, [np.unique(t[y]), np.unique(t[~y])]
    B = [np.concatenate([where[k] for c in names for k in rng.choice(c, len(c))]) for _ in range(2000)]
    rows = []
    for a, b in (("AI_opt", "DriveSafe last minute"), ("AI_opt without memory", "DriveSafe last minute"), ("AI_opt", "DriveSafe trip so far")):
        d = [bal(pred[a][i], y[i]) - bal(pred[b][i], y[i]) for i in B]
        rows.append({"difference": f"{a} minus {b}", "points": bal(pred[a], y) - bal(pred[b], y), "low": np.percentile(d, 2.5),
                     "high": np.percentile(d, 97.5), "share_above_zero": np.mean(np.array(d) > 0)})
    save(rows, "report_differences.csv")
    Z = np.nan_to_num(X)
    mu, sd = Z.mean(0), Z.std(0) + 1e-9
    probe = np.vstack([mu, mu + np.diag(sd)])

    def weights(m):
        s = fit(Z[m], y[m].astype(float), 1e-2)(probe)
        return s[1:] - s[0]
    folds = np.array([weights(drv != d) for d in np.unique(drv)])
    save([{"input": n, "weight": a, "lowest": lo, "highest": hi} for n, a, lo, hi in
          zip(NAMES, weights(np.ones(len(y), bool)), folds.min(0), folds.max(0))], "report_weights.csv")
    raw, rows = pd.read_csv(os.path.join(DATA_DIR, "clean", "uah.csv.gz")), []
    for name, (sv, sa, sg, sl) in LEVELS.items():
        rng, d, n = np.random.default_rng(0), raw.copy(), len(raw)
        d["speed_kmh"] = (d["speed_kmh"] + rng.normal(0, sv, n)).clip(lower=0)
        d["accel"] = d["accel"] + rng.normal(0, sa, n)
        d["gap_m"] = np.where(d["gap_m"] > 0, d["gap_m"] * (1 + rng.normal(0, sg, n)).clip(0.05), d["gap_m"])
        d["wave_m"] = d["wave_m"] + rng.normal(0, sl, n)
        d = d[d["speed_kmh"] >= 5].sort_values(["vid", "t"])
        T = {k: {c: g[c].to_numpy(float) for c in ("t", "speed_kmh", "accel", "gap_m", "wave_m", "speed_limit_kmh")} for k, g in d.groupby("vid")}
        N = inputs(w, T, NOW)
        for model in ("AI_opt", "formula"):
            s, p = held_out(N, y, drv, model, 1e-2)
            rows.append({"noise": name, "model": model, "balanced_accuracy": bal(p, y), "auc": auc(s, y)})
    save(rows, "report_noise.csv")
    rows = []
    for name, f in (("|a|", lambda a: np.minimum(np.abs(a) / 5, 1)), ("a with its sign", lambda a: np.clip(a / 5, -1, 1)),
                    ("a squared", lambda a: np.minimum(np.abs(a) / 5, 1) ** 2), ("no acceleration term", lambda a: a * np.nan)):
        S = X.copy()
        for trip, g in w.groupby("trip"):
            t, a = trips[trip]["t"], trips[trip]["accel"]
            for i, end in zip(g.index, g["end"]):
                S[i, 1] = np.nanmean(f(a[(t > end - 60) & (t <= end)]))
        s, p = held_out(S, y, drv, "formula", 1e-2)
        rows.append({"form": name, "auc_term_alone": auc(np.nan_to_num(S[:, 1]), y) if name[0] != "n" else np.nan,
                     "auc_index": auc(s, y), "balanced_accuracy": bal(p, y)})
    save(rows, "report_signed.csv")


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main()
