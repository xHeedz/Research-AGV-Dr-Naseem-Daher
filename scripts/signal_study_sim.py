"""
Signal study, second check: do the signals that help on UAH also help on the simulated roads?

    python scripts/signal_study_sim.py

Cars of the US roads (data/clean/planted.csv.gz), first 60 moving seconds per car, as in
scripts/transfer_three_countries.py. Fit on seeds 0 to 4, scored on the validation seeds 5 and 6 only (no test seed is
used). Compared: the four terms, plus speed over the posted limit, plus jerk, plus both; and the same additions to the
seven input model (four terms + speed over traffic, short headway share, 90th percentile |a|).
Caveat: the aggressive vehicle type is given a larger driver imperfection (sigma) in SUMO, so jerk is partly planted.
Outputs data/signal_study_sim.csv
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA_DIR  # noqa: E402
import transfer_three_countries as tt  # noqa: E402


def extra(d, T=60):
    d = d[d["speed_kmh"] >= 5].sort_values(["vid", "t"]).copy()
    d["k"] = d.groupby("vid").cumcount()
    d = d[d["k"] < T]
    dt = d.groupby("vid")["t"].diff()
    jerk = (d.groupby("vid")["accel"].diff() / dt).where(dt <= 1.5)
    over = ((d["speed_kmh"] - d["speed_limit_kmh"]) / d["speed_limit_kmh"]).clip(0, 1).where(d["speed_limit_kmh"] > 0)
    o15 = (d["speed_kmh"] > 1.15 * d["speed_limit_kmh"]).astype(float).where(d["speed_limit_kmh"] > 0)
    d = d.assign(jabs=jerk.abs(), over=over, o15=o15)
    return d.groupby("vid").agg(jerk90=("jabs", lambda x: float(np.nanquantile(x, 0.9)) if x.notna().any() else 0.0),
                                rel_limit=("over", "mean"), o15=("o15", "mean"))


def main():
    d = pd.read_csv(os.path.join(DATA_DIR, "clean", "planted.csv.gz"))
    d = d[d["label"].isin(["aggressive", "normal", "conservative"])]
    cars = tt.per_car(d[[c for c in tt.COLS if c in d]], T=60)
    cars = cars.join(extra(d)).fillna({"jerk90": 0.0, "rel_limit": 0.0, "o15": 0.0})
    cars["y"] = (cars["label"] == "aggressive").astype(int)
    cars[tt.INPUTS] = cars[tt.INPUTS].fillna(0.0)
    fit, val = cars[cars["group"].isin(tt.FIT)], cars[cars["group"].isin(tt.VAL)]
    sets = {"four terms": tt.TERMS,
            "four terms + speed over the limit": tt.TERMS + ["o15"],
            "four terms + jerk": tt.TERMS + ["jerk90"],
            "four terms + both": tt.TERMS + ["o15", "jerk90"],
            "seven inputs (transfer model)": tt.INPUTS,
            "seven inputs + jerk": tt.INPUTS + ["jerk90"],
            "seven inputs + speed over the limit": tt.INPUTS + ["o15"]}
    rows = []
    for name, cols in sets.items():
        mu, sd = fit[cols].mean(), fit[cols].std().replace(0, 1)
        w = tt.logit_fit(((fit[cols] - mu) / sd).to_numpy(), fit["y"].to_numpy())
        s_fit = tt.logit(w, ((fit[cols] - mu) / sd).to_numpy())
        cut = tt.best_cut(s_fit, fit["y"].to_numpy())
        for scen, g in val.groupby("scen"):
            s = tt.logit(w, ((g[cols] - mu) / sd).to_numpy())
            rows.append(dict(inputs=name, road=tt.ENV_NAME.get(scen, scen), cars=len(g),
                             auc=round(tt.auc(g["y"].to_numpy(), s), 4),
                             balanced_acc=round(tt.balanced(g["y"].to_numpy(), s, cut)[0], 4)))
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(DATA_DIR, "signal_study_sim.csv"), index=False)
    print(r.pivot(index="road", columns="inputs", values="balanced_acc").round(3).to_string())
    print(r.groupby("inputs")[["auc", "balanced_acc"]].mean().round(4).to_string())
    print("single AUC on validation:", {c: round(tt.auc(val["y"].to_numpy(), val[c].to_numpy()), 3)
                                        for c in ["jerk90", "o15", "rel_limit", "a90", "tv", "ta", "tg", "tl"]})


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main()
