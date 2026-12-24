"""
Is the high accuracy on simulated American roads a leak or an easy test?   python scripts/simulation_checks.py   (about 20 s)

Test cars whose inputs equal those of a car used in the fit, and the accuracy of one input alone, the share of following
time with a headway below 1 s, on simulated and on real drivers.
Output data/simulation_checks.csv
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA_DIR  # noqa: E402
import transfer_three_countries as T  # noqa: E402


def simulation():
    us = T.relative(T.load(120))
    us = us[us["country"] == "US"]
    fit, new, y = us["group"].isin(T.FIT).to_numpy(), us["group"].isin(T.FINAL).to_numpy(), us["y"].to_numpy()
    X = us[[c + "_r" for c in T.INPUTS]].to_numpy()
    seen = set(map(tuple, np.round(X[fit], 9)))
    x = us["hw_short"].fillna(0).to_numpy(float)
    cut = T.best_cut(x[fit], y[fit])
    ba, hit, clear = T.balanced(y[new], x[new], cut)
    u = pd.read_csv(os.path.join(DATA_DIR, "clean", "uah.csv.gz"))
    u = u[u["label"].isin(["aggressive", "normal"])].assign(lane=np.nan, traffic_kmh=np.nan)
    u = u.assign(vid=u["vid"] + "@" + (u["t"] // 120).astype(int).astype(str), scenario="uah_" + u["scenario"])
    q = T.per_car(u, T=120, min_s=30)
    yr, d, r = (q["label"] == "aggressive").astype(int).to_numpy(), q["group"].astype(str).to_numpy(), q["hw_short"].fillna(0).to_numpy(float)
    p = np.zeros(len(yr), bool)
    for k in np.unique(d):
        p[d == k] = r[d == k] > T.best_cut(r[d != k], yr[d != k])
    one = [("simulated: cars in the fit", fit.sum()), ("simulated: test cars", new.sum()),
           ("simulated: test cars equal to a car of the fit", sum(tuple(v) in seen for v in np.round(X[new], 9))),
           ("short headway alone, simulated: cut off", cut), ("short headway alone, simulated: balanced accuracy", ba),
           ("short headway alone, simulated: aggressive caught", hit), ("short headway alone, simulated: others cleared", clear),
           ("short headway, simulated: median aggressive", np.median(x[new & (y == 1)])),
           ("short headway, simulated: median others", np.median(x[new & (y == 0)])),
           ("short headway alone, real: balanced accuracy", 0.5 * (p[yr == 1].mean() + (~p[yr == 0]).mean())),
           ("short headway, real: median aggressive", np.median(r[yr == 1])),
           ("short headway, real: median normal", np.median(r[yr == 0]))]
    return [(n, float(v)) for n, v in one]


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    out = pd.DataFrame(simulation(), columns=["check", "value"]).round(6)
    out.to_csv(os.path.join(DATA_DIR, "simulation_checks.csv"), index=False)
    print(out.round(4).to_string(index=False))
