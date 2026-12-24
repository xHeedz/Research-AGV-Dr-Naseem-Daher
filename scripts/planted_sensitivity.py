"""
Do the simulated results rest on the driver settings that have no source?   python scripts/planted_sensitivity.py

Following headway and speed of the planted types match real percentiles (scripts/source_checks.py). Acceleration,
deceleration, imprecision (sigma) and lane change assertiveness do not have a source. Here every type gets the values of
the normal type for these four, so that only headway and speed separate the types. Medium highway, merge and
intersection, seeds 15 to 17, the same random seeds as the stored runs, scored by the unchanged US model (two minutes).
The simulation runs in data/sumo_planted_equal/. Output data/planted_sensitivity.csv
"""
import os
import sys
import warnings
from multiprocessing import get_context

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA_DIR  # noqa: E402

SCEN, SEEDS = [("highway", "medium"), ("merge", "medium"), ("urban", "medium")], (15, 16, 17)
SAME = ("accel", "decel", "sigma", "lcAssertive")


def one(job):
    import planted_drivers as P
    for t in P.TYPES.values():
        t.update({k: P.TYPES["normal"][k] for k in SAME})
    return P.run(job)


def main(workers):
    import planted_drivers as P
    import build_clean_tables as C
    import transfer_three_countries as T
    from datasets.cleaning import clean
    out = os.path.join(DATA_DIR, "sumo_planted_equal")
    nets = P.networks()
    with get_context("spawn").Pool(workers) as pool:
        pool.map(one, [(s, d, k, nets, out) for s, d in SCEN for k in SEEDS], chunksize=1)
    d, _ = clean(C.planted("sumo_planted_equal"), "planted")
    q = T.per_car(d.assign(lane=np.nan), T=120, min_s=30)
    cars = T.load(120)
    us = cars[cars["country"] == "US"]
    key = us["scen"]
    ref = us[us["group"].isin(T.FIT)].groupby("scen")[T.INPUTS]
    med, iqr = ref.median(), ref.quantile(0.75) - ref.quantile(0.25)
    iqr = iqr.where(iqr > 0, ref.std())

    def rel(x):
        k = x["scen"]
        return np.column_stack([((x[c] - k.map(med[c])) / k.map(iqr[c])).fillna(0).clip(-10, 10) for c in T.INPUTS])
    fit = key.index.isin(us.index[us["group"].isin(T.FIT)])
    w = T.logit_fit(rel(us[fit]), us["y"][fit].to_numpy())
    cut = T.best_cut(T.logit(w, rel(us[fit])), us["y"][fit].to_numpy())
    rows = []
    for name, x in (("planted table", us[us["group"].isin(SEEDS)]), ("only headway and speed differ", q)):
        for s, dn in SCEN:
            g = x[x["scen"] == f"{s}_{dn}"]
            y = (g["label"] == "aggressive").astype(int).to_numpy()
            z = T.logit(w, rel(g))
            rows.append({"driver settings": name, "road": f"{s}_{dn}", "cars": len(g), "balanced_accuracy": T.balanced(y, z, cut)[0],
                         "auc": T.auc(y, z)})
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(DATA_DIR, "planted_sensitivity.csv"), index=False)
    print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
