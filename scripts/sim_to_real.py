"""
What the 95 to 99% on simulated roads is worth on real people.  (Dr. Daher, 23 Dec 2026)   python scripts/sim_to_real.py

The transfer model of scripts/transfer_three_countries.py (index and three cues, fitted on the simulated American roads,
inputs relative to the road) is applied to the real labelled drivers of UAH-DriveSet, cut into pieces of two minutes, with
exactly the same inputs. The cut off is taken from the simulation, and from the other five real drivers.
Also the AUC of every single input in simulation and on real drivers: an input that reads back a planted setting shows
as nearly perfect in simulation only. Output data/sim_to_real.csv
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

I = T.INPUTS


def relative(d, ref):
    g = d[ref].groupby("scen")[I]
    med, iqr = g.median(), g.quantile(0.75) - g.quantile(0.25)
    iqr = iqr.where(iqr > 0, d[ref].groupby("scen")[I].std())
    k = d["scen"]
    return np.column_stack([((d[c] - k.map(med[c])) / k.map(iqr[c]).replace(0, np.nan)).fillna(0).clip(-10, 10) for c in I])


def main():
    us = T.load(120)
    us = us[us["country"] == "US"]
    u = pd.read_csv(os.path.join(DATA_DIR, "clean", "uah.csv.gz"))
    u = u[u["label"].isin(["aggressive", "normal"])].assign(lane=np.nan, traffic_kmh=np.nan)
    u = u.assign(vid=u["vid"] + "@" + (u["t"] // 120).astype(int).astype(str), scenario="uah_" + u["scenario"])
    q = T.per_car(u, T=120, min_s=30)
    y, drv = (q["label"] == "aggressive").astype(int).to_numpy(), q["group"].astype(str).to_numpy()
    fit, new = us["group"].isin(T.FIT).to_numpy(), us["group"].isin(T.FINAL).to_numpy()
    R, ys = relative(us, fit), us["y"].to_numpy()
    w = T.logit_fit(R[fit], ys[fit])
    cut = T.best_cut(T.logit(w, R[fit]), ys[fit])
    s_sim, s = T.logit(w, R[new]), T.logit(w, relative(q, np.ones(len(q), bool)))

    def real_cut(score):
        p = np.zeros(len(y), bool)
        for d in np.unique(drv):
            p[drv == d] = score[drv == d] > T.best_cut(score[drv != d], y[drv != d])
        return 0.5 * (p[y == 1].mean() + (~p[y == 0]).mean())
    rows = [("simulated American roads, unseen seeds", T.balanced(ys[new], s_sim, cut)[0], T.auc(ys[new], s_sim)),
            ("real UAH drivers, cut off from the simulation", T.balanced(y, s, cut)[0], T.auc(y, s)),
            ("real UAH drivers, cut off from the other real drivers", real_cut(s), T.auc(y, s)),
            ("plain index on the same real pieces", real_cut(q["score"].to_numpy()), T.auc(y, q["score"].to_numpy()))]
    out = pd.DataFrame(rows, columns=["test", "balanced_accuracy", "auc"])
    single = pd.DataFrame([(f"input {c}, simulated / real", np.nan, T.auc(ys[new], us[c].to_numpy()[new].astype(float)), T.auc(y, q[c].fillna(0)))
                           for c in I], columns=["test", "balanced_accuracy", "auc", "auc_real"])
    out = pd.concat([out, single])
    out.to_csv(os.path.join(DATA_DIR, "sim_to_real.csv"), index=False)
    print(len(q), "real pieces of two minutes")
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main()
