"""
Numbers of the paper that depend on a cut off, all with one rule: equal errors on the training drivers, no search grid,
memory without unseen signals (scripts/ai_opt_robust.py).   python scripts/paper_numbers.py   -> data/paper_numbers.csv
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
from constants_audit import NOW, W, bal, fit, inputs, tables  # noqa: E402
from drivesafe_compare import auc  # noqa: E402

N = ["speed", "acceleration", "gap", "lane", "memory", "over the limit", "headway below 0.5 s", "harsh brakes", "harsh accelerations"]


def main():
    w, trips = tables()
    y, drv, t = (w["label"] == "aggressive").to_numpy(), w["driver"].to_numpy(), w["trip"].to_numpy()
    base = {**NOW, "memw": "final"}
    X = inputs(w, trips, base)

    def run(Z, fixed=False):
        s, p, Z = np.zeros(len(y)), np.zeros(len(y), bool), Z if fixed else np.nan_to_num(Z)
        for d in np.unique(drv):
            te = drv == d
            f = (lambda i: Z[i]) if fixed else (lambda i, g=fit(Z[~te], y[~te].astype(float), 1e-2): g(Z[i]))
            s[te] = f(te)
            p[te] = s[te] > equal(f(~te), y[~te])
        return s, p

    def plain(Z):
        k = ~np.isnan(Z[:, :4])
        return 100 * (np.where(k, Z[:, :4], 0) * W).sum(1) / (k * W).sum(1)
    res = {"formula, unknown left out": run(plain(X), True), "formula, unknown as zero": run(100 * (np.nan_to_num(X[:, :4]) * W).sum(1), True),
           "formula, deduced scales": run(plain(inputs(w, trips, {**base, "a": 3.4, "lane": 0.62})), True), "AI_opt": run(X), "four terms": run(X[:, :4]), "four cues": run(X[:, 5:]), "terms and cues": run(np.delete(X, 4, 1))}
    res.update({f"without {n}": run(np.delete(X, i, 1)) for i, n in enumerate(N)})
    res.update({f"memory {m} s": run(inputs(w, trips, {**base, "tau": m})) for m in (60, 150, 600, 1200)})
    z = pd.read_csv(os.path.join(DATA_DIR, "signal_study_windows.csv"))
    assert (z["trip"] == w["trip"]).all() and np.allclose(z["end"], w["end"])
    six = np.c_[X[:, :4], X[:, 5], z["jerk90"].clip(upper=1)]
    res["four terms, over the limit and jerk"] = run(six)
    res["AI_opt and jerk"] = run(np.c_[X, z["jerk90"].clip(upper=1)])
    where, rng = {q: np.flatnonzero(t == q) for q in np.unique(t)}, np.random.default_rng(0)
    names = [np.unique(t[y]), np.unique(t[~y])]
    B = [np.concatenate([where[q] for c in names for q in rng.choice(c, len(c))]) for _ in range(2000)]
    ref = {q: "AI_opt" for q in res}
    ref["four terms, over the limit and jerk"] = "four terms"
    ref["formula, unknown as zero"] = ref["formula, deduced scales"] = "formula, unknown left out"
    rows = []
    for q, (s, p) in res.items():
        d = [bal(p[i], y[i]) - bal(res[ref[q]][1][i], y[i]) for i in B]
        rows.append({"model": q, "balanced_accuracy": bal(p, y), "auc": auc(s, y), "against": ref[q],
                     "change": bal(p, y) - bal(res[ref[q]][1], y), "low": np.percentile(d, 2.5), "high": np.percentile(d, 97.5)})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(DATA_DIR, "paper_numbers.csv"), index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main()
