"""
The closed form formula with the shapes the KAN learned (scripts/kan_formula.py): acceleration straight instead of
squared, speed curved (cubed) instead of straight. Each change on its own and both together, against the reference.

    python scripts/kan_shapes_formula.py [--step 0.05]

Terms are window means (data/clean/windows_raw_*.csv.gz, as the KAN saw them):
  speed     reference: mean v / 150              curved: (mean v / 150)^3
  accel     reference: mean (|a| / 5)^2          straight: mean |a| / 5
  gap, lane unchanged (reference t_prox2, t_wave)
Weights refitted per variant on the same grid and criterion as scripts/fit_reference_weights.py (UAH aggressive vs
normal, planted aggressive vs normal and normal vs conservative, planted seeds 0 to 6). Tests: UAH leave one driver
out (weights refitted without the held out driver), planted seeds 7 to 9.
Outputs data/kan_shapes_formula.csv, data/kan_shapes_weights.json
"""
import argparse
import itertools
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA_DIR  # noqa: E402
from fit_reference_weights import auc_cols, scores_all  # noqa: E402

CLEAN = os.path.join(DATA_DIR, "clean")
TEST_SEEDS = (7, 8, 9)
VARIANTS = {"reference": ("linear", "squared"), "accel straight": ("linear", "straight"),
            "speed curved": ("cubed", "squared"), "KAN shapes (both)": ("cubed", "straight")}


def terms(w, speed, accel):
    s = w["r_speed"].clip(upper=1.0)
    s = s ** 3 if speed == "cubed" else s
    a = w["r_accel"] if accel == "straight" else w["t_accel2"]
    return np.c_[s, a, w["t_prox2"], w["t_wave"]]


def grid(step):
    n = int(round(1 / step))
    return np.array([g for g in itertools.product(range(n + 1), repeat=4) if sum(g) == n], dtype=float) / n


def pair(w, T, pos, neg):
    m = w["label"].isin([pos, neg]).to_numpy()
    return T[m], (w.loc[m, "label"] == pos).astype(int).to_numpy()


def crit(sets, G):
    return np.nanmean([auc_cols(scores_all(T, G), y) for T, y in sets], axis=0)


def main(step):
    uah = pd.read_csv(os.path.join(CLEAN, "windows_raw_uah.csv.gz"))
    uah = uah[uah["label"].isin(["normal", "aggressive"])].reset_index(drop=True)
    pl = pd.read_csv(os.path.join(CLEAN, "windows_raw_planted.csv.gz"))
    rng = np.random.default_rng(0)
    fit = pl[~pl["group"].isin(TEST_SEEDS)]
    fit = pd.concat([g.iloc[rng.permutation(len(g))[:15000]] for _, g in fit.groupby("label")]).reset_index(drop=True)
    test = pl[pl["group"].isin(TEST_SEEDS)].reset_index(drop=True)
    G = grid(step)
    rows, weights = [], {}
    for name, (sp, ac) in VARIANTS.items():
        Tu, Tf, Tt = terms(uah, sp, ac), terms(fit, sp, ac), terms(test, sp, ac)
        fit_sets = [pair(fit, Tf, "aggressive", "normal"), pair(fit, Tf, "normal", "conservative")]
        best = G[int(np.nanargmax(crit([pair(uah, Tu, "aggressive", "normal")] + fit_sets, G)))]
        weights[name] = [float(x) for x in best]
        lodo = []
        for drv in sorted(uah["group"].unique()):
            tr, te = (uah["group"] != drv).to_numpy(), (uah["group"] == drv).to_numpy()
            w = G[int(np.nanargmax(crit([pair(uah[tr], Tu[tr], "aggressive", "normal")] + fit_sets, G)))]
            T, y = pair(uah[te], Tu[te], "aggressive", "normal")
            lodo.append(float(auc_cols(scores_all(T, w[None]), y)[0]))
        row = {"variant": name, "speed": sp, "accel": ac, "weights": " / ".join(f"{x:.2f}" for x in best),
               "uah_lodo": float(np.mean(lodo)), **{f"uah_{d}": v for d, v in zip(sorted(uah["group"].unique()), lodo)}}
        for pos, neg in [("aggressive", "normal"), ("normal", "conservative")]:
            T, y = pair(test, Tt, pos, neg)
            row[f"sumo_{pos[0].upper()}_vs_{neg[0].upper()}"] = float(auc_cols(scores_all(T, best[None]), y)[0])
        rows.append(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(DATA_DIR, "kan_shapes_formula.csv"), index=False)
    json.dump({"terms": ["speed", "accel", "gap", "lane"], "weights": weights, "grid_step": step},
              open(os.path.join(DATA_DIR, "kan_shapes_weights.json"), "w"), indent=2)
    print(r[["variant", "weights", "uah_lodo", "sumo_A_vs_N", "sumo_N_vs_C"]].round(3).to_string(index=False))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    p = argparse.ArgumentParser()
    p.add_argument("--step", type=float, default=0.05)
    main(p.parse_args().step)
