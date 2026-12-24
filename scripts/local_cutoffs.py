"""
Where every cut off comes from, and how many labelled local drivers are needed to place one.  (Hadi, 24 Dec 2026)

    python scripts/local_cutoffs.py            about one minute

Three country model of scripts/transfer_three_countries.py (index and three cues, two minutes per car), nothing refitted
and nothing chosen here: the model and the splits are those of the published table (fit on seeds 0 to 4, final test on 15 to 19).

1. the cut off in use on every road and its result, with two rules on the same labelled drivers:
   "best balanced accuracy" (used in the transfer tests) and "equal errors" (used on UAH)
2. the same with only n labelled local drivers, half of them aggressive, drawn 500 times
3. from simulation to the real UAH drivers: the two cut offs and what each one catches
4. balanced accuracy at every cut off, on the drivers that place it (American, Indian arterial, real UAH)
Outputs data/local_cutoffs.csv, data/local_cutoffs_drivers.csv, data/local_cutoffs_curve.csv
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA_DIR  # noqa: E402
import sim_to_real as sr  # noqa: E402
import transfer_three_countries as t  # noqa: E402

R = [c + "_r" for c in t.INPUTS]


def equal_errors(s, y):
    """the score at which the share of missed aggressive drivers equals the share of false alarms"""
    c = np.unique(s)
    miss = np.searchsorted(np.sort(s[y == 1]), c, side="right") / (y == 1).sum()
    false = 1 - np.searchsorted(np.sort(s[y == 0]), c, side="right") / (y == 0).sum()
    return float(c[int(np.argmin(np.abs(miss - false)))])


def every_cut(place, s, y):
    c = np.linspace(-6, 4, 401)
    return pd.DataFrame({"place": place, "cut": c, "balanced_accuracy": [t.balanced(y, s, x)[0] for x in c]})


def main():
    cars = t.relative(t.load(120))
    us = cars[(cars["country"] == "US") & cars["group"].isin(t.FIT)]
    w = t.logit_fit(us[R].to_numpy(), us["y"].to_numpy())
    cars["s"] = t.logit(w, cars[R].to_numpy())
    us = cars.loc[us.index]
    cut_us = t.best_cut(us["s"].to_numpy(), us["y"].to_numpy())
    rows, curve, rng = [], [], np.random.default_rng(0)
    ind = cars[(cars["scen"] == "india_medium") & cars["group"].isin(t.FIT)]
    lines = [every_cut("American", us["s"].to_numpy(), us["y"].to_numpy()), every_cut("Indian", ind["s"].to_numpy(), ind["y"].to_numpy())]
    for road, g in cars.groupby("scen"):
        a, e = g[g["group"].isin(t.FIT)], g[g["group"].isin(t.FINAL)]
        s, y, se, ye = a["s"].to_numpy(), a["y"].to_numpy(), e["s"].to_numpy(), e["y"].to_numpy()
        for rule, c in (("American cut off", cut_us), ("best balanced accuracy", t.best_cut(s, y)), ("equal errors", equal_errors(s, y))):
            b, caught, clear = t.balanced(ye, se, c)
            rows.append(dict(road=road, country=t.country(road), rule=rule, labelled=len(us) if rule[0] == "A" else len(a), cut=c,
                             balanced_accuracy=b, aggressive_caught=caught, others_cleared=clear))
        if t.country(road) == "US":
            continue
        one, two = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        for n in (10, 20, 50, 100, 200):
            got = {"best balanced accuracy": [], "equal errors": []}
            for _ in range(500):
                i = np.r_[rng.choice(one, n // 2, replace=False), rng.choice(two, n // 2, replace=False)]
                for rule, f in (("best balanced accuracy", t.best_cut), ("equal errors", equal_errors)):
                    got[rule].append(t.balanced(ye, se, f(s[i], y[i]))[0])
            for rule, v in got.items():
                curve.append(dict(road=road, drivers=n, rule=rule, mean=np.mean(v), low=np.percentile(v, 5), high=np.percentile(v, 95)))

    u = pd.read_csv(os.path.join(DATA_DIR, "clean", "uah.csv.gz"))                     # the same steps as scripts/sim_to_real.py
    u = u[u["label"].isin(["aggressive", "normal"])].assign(lane=np.nan, traffic_kmh=np.nan)
    u = u.assign(vid=u["vid"] + "@" + (u["t"] // 120).astype(int).astype(str), scenario="uah_" + u["scenario"])
    q = t.per_car(u, T=120, min_s=30)
    y, drv = (q["label"] == "aggressive").astype(int).to_numpy(), q["group"].astype(str).to_numpy()
    raw = t.load(120)
    raw = raw[raw["country"] == "US"]
    fit = raw["group"].isin(t.FIT).to_numpy()
    X = sr.relative(raw, fit)
    w = t.logit_fit(X[fit], raw["y"].to_numpy()[fit])
    c = t.best_cut(t.logit(w, X[fit]), raw["y"].to_numpy()[fit])
    s = t.logit(w, sr.relative(q, np.ones(len(q), bool)))
    for rule, f in (("simulated cut off", None), ("best balanced accuracy", t.best_cut), ("equal errors", equal_errors)):
        cut = np.full(len(y), c) if f is None else np.zeros(len(y))
        for d in np.unique(drv) if f else ():
            cut[drv == d] = f(s[drv != d], y[drv != d])
        p = s > cut
        rows.append(dict(road="real UAH drivers", country="UAH", rule=rule, labelled=int(fit.sum()) if f is None else len(y), cut=np.median(cut),
                         cut_low=cut.min(), cut_high=cut.max(), balanced_accuracy=0.5 * (p[y == 1].mean() + (~p[y == 0]).mean()),
                         aggressive_caught=p[y == 1].mean(), others_cleared=(~p[y == 0]).mean()))
    pd.concat([*lines, every_cut("UAH", s, y)]).to_csv(os.path.join(DATA_DIR, "local_cutoffs_curve.csv"), index=False)
    rows, curve = pd.DataFrame(rows), pd.DataFrame(curve)
    rows.to_csv(os.path.join(DATA_DIR, "local_cutoffs.csv"), index=False)
    curve.to_csv(os.path.join(DATA_DIR, "local_cutoffs_drivers.csv"), index=False)
    pd.set_option("display.width", 220)
    print(rows.round(3).to_string(index=False))
    print(curve.round(3).to_string(index=False))
    print("pieces of real drivers", len(y), "aggressive", int(y.sum()))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main()
