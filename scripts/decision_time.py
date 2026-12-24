"""
How long does it take to call a driver aggressive?  (Dr. Daher, 23 Dec 2026)

    python scripts/decision_time.py

UAH, every driver held out in turn, watching starts every 10 s of each trip (2,031 starts). One start per minute gives 346, and
the result then depends on which second of the minute is taken (84.6 to 88.1% after 30 s). After n watched seconds:
    index      the four terms with the fixed weights, cut off "equal errors" on the training drivers
    AI_opt(n)  the inputs of AI_opt over the watched seconds only (four terms, time 15% over the limit, headway under
               0.5 s, brakes over 0.19 g and accelerations over 0.12 g per minute), one logistic regression per n.
               The 5 min memory is left out: it equals the terms while everything watched is recent
    AI_opt(n) + jerk   the same with jerk and sideways acceleration
Acts: an act is one of the four behaviours of model/driver_state.py kept up for HOLD seconds in a row (3 s: length after
which OLG Hamm, 1 RBs 78/13, no longer calls a short distance momentary; 3.5 s: gaze limit of EU 2023/2590). Reported:
share of starting points with at least one act within n seconds, aggressive and normal trips.
against_60: difference from the same model after 60 s, on the same resampled trips.
Intervals: whole trips resampled 2,000 times. Outputs data/decision_time.csv, data/decision_time_acts.csv
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA_DIR  # noqa: E402
from ai_opt_robust import equal  # noqa: E402
from constants_audit import bal, fit  # noqa: E402
from drivesafe_compare import auc  # noqa: E402
from model.driver_state import EDGE_M, HARSH, HEADWAY_S, OVER  # noqa: E402
from model.final_index import WEIGHTS  # noqa: E402
from ppo_belief import load  # noqa: E402

SECONDS = [3, 5, 10, 15, 20, 30, 45, 60, 90, 120, 180]
AI_OPT = [0, 1, 2, 3, 4, 5, 11, 12]                 # columns of load(): four terms, over 15%, under 0.5 s, brakes, starts
JERK = [6, 7]
HOLD = 3
EVERY = 10                                           # a start every 10 s


def means(s, a, n):
    c = s["n"][a + n] - s["n"][a]
    return np.where(c > 0, (s["sum"][a + n] - s["sum"][a]) / np.maximum(c, 1), np.nan)


def plain(m):
    k = ~np.isnan(m[:, :4])
    return 100 * (np.where(k, m[:, :4], 0) * WEIGHTS).sum(1) / np.maximum((k * WEIGHTS).sum(1), 1e-9)


def table(trips, n, step):
    rows = [(means(s, a, min(n, s["T"] - a)), s["y"], s["trip"], s["driver"], a) for s in trips
            for a in range(0, s["T"] - 30 + 1, step)]
    return np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), np.array([r[2] for r in rows]), np.array([r[3] for r in rows])


def accuracy(trips):
    out, draws, boot = [], None, {}
    for n in SECONDS:
        X, y, trip, drv = table(trips, n, EVERY)
        F, yf, df = X, y, drv
        if draws is None:
            names, rng = [np.unique(trip[y]), np.unique(trip[~y])], np.random.default_rng(0)
            draws = [pd.Series(np.concatenate([rng.choice(c, len(c)) for c in names])).value_counts() for _ in range(2000)]
            W = np.array([d.reindex(trip).fillna(0).to_numpy() for d in draws])
        for name, cols in (("index", None), ("AI_opt(n)", AI_OPT), ("AI_opt(n) + jerk", AI_OPT + JERK)):
            s, p = np.zeros(len(y)), np.zeros(len(y), bool)
            for d in np.unique(drv):
                te, tr = drv == d, df != d
                if cols is None:
                    a, b = plain(F[tr]), plain(X[te])
                else:
                    f = fit(np.nan_to_num(F[tr][:, cols]), yf[tr].astype(float), 1e-2)
                    a, b = f(np.nan_to_num(F[tr][:, cols])), f(np.nan_to_num(X[te][:, cols]))
                s[te], p[te] = b, b > equal(a, yf[tr])
            B = 0.5 * ((W[:, y] * p[y]).sum(1) / W[:, y].sum(1) + (W[:, ~y] * ~p[~y]).sum(1) / W[:, ~y].sum(1))
            out.append({"seconds": n, "model": name, "balanced_accuracy": bal(p, y), "low": np.percentile(B, 2.5),
                        "high": np.percentile(B, 97.5), "auc": auc(s, y)})
            boot[n, name] = B
    out = pd.DataFrame(out)
    at60 = out[out["seconds"] == 60].set_index("model")["balanced_accuracy"]
    out["against_60"] = out["balanced_accuracy"] - out["model"].map(at60)
    d = [boot[n, m] - boot[60, m] for n, m in zip(out["seconds"], out["model"])]
    out["against_60_low"], out["against_60_high"] = np.percentile(d, 2.5, axis=1), np.percentile(d, 97.5, axis=1)
    return out


def acts(trips):
    rows = []
    for s in trips:
        A = s["acts"]
        run = np.zeros(A.shape, int)
        for t in range(len(A)):
            run[t] = np.where(A[t], (run[t - 1] if t else 0) + 1, 0)
        start = run == HOLD
        for a in range(0, s["T"] - 30 + 1, EVERY):
            r = {"trip": s["trip"], "y": s["y"], "left": s["T"] - a}
            for n in SECONDS:
                # an act counts when its HOLD seconds lie inside the watched seconds
                r[n] = bool(start[a + HOLD - 1:a + n].any()) if n >= HOLD else False
            rows.append(r)
    r = pd.DataFrame(rows)
    return pd.DataFrame([{"seconds": n, "aggressive": r[n][r["y"]].mean(), "normal": r[n][~r["y"]].mean(),
                          "balanced_accuracy": bal(r[n].to_numpy(bool), r["y"].to_numpy(bool))} for n in SECONDS])


def main():
    trips = load(extra=True)
    a = accuracy(trips)
    a.to_csv(os.path.join(DATA_DIR, "decision_time.csv"), index=False)
    print((a.pivot(index="seconds", columns="model", values="balanced_accuracy") * 100).round(1).to_string())
    print((a.pivot(index="seconds", columns="model", values="auc")).round(3).to_string())
    print(a[a["model"] == "AI_opt(n) + jerk"].round(3).to_string(index=False))
    b = acts(trips)
    b.to_csv(os.path.join(DATA_DIR, "decision_time_acts.csv"), index=False)
    print(b.round(3).to_string(index=False))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main()
