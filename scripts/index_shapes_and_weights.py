"""
Section III.B: the shapes and the weights of the four terms, with Table I.

    python scripts/index_shapes_and_weights.py

Means over windows of 10 s. Data: UAH drivers (instructed), 7,000 simulated US drivers (planted type; 4,000 of seeds 0 to 6
for fitting and 3,000 of seeds 7 to 9 for testing) and 20,000 highD vehicles (rule broken in the second half of the track).
Weights: all 1,771 ways to share 100 points among the terms in steps of 5. The chosen set has the best mean of three AUCs:
UAH aggressive against normal, simulated aggressive against normal, simulated normal against conservative.

Writes results/index_shapes.csv                  72 combinations of powers, each with its own best weights
       results/index_weights.csv                 AUC of every weight set for the chosen shapes
       results/index_weights_table.csv           Table I
       results/index_weights_without_driver.csv  best set without each UAH driver
"""
import itertools
import os
import sys
from multiprocessing import get_context

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from complete_model.data import breaks_rule, halves  # noqa: E402
from model.final_index import ALPHA, WEIGHTS, closeness  # noqa: E402
from model.statistics import auc_of_columns, weighted_scores  # noqa: E402
from paths import clean_table, result  # noqa: E402

SETS = np.array([w for w in itertools.product(range(21), repeat=4) if sum(w) == 20], float) / 20
POWERS = {"v": (1, 2, 3, 4), "a": (0.5, 1, 2), "g": (1, 2), "l": (0.5, 1, 2)}
CHOSEN = ["v2", "a1", "g2", "l1"]
SHARED = {}
SHAPES = [f"{k}{p}" for k, powers in POWERS.items() for p in powers]


def powers(d):
    """every term of every second, raised to every power"""
    gap, v = d["gap_m"].to_numpy(float), d["speed_kmh"].to_numpy(float)
    alpha = d["environment"].map(ALPHA).to_numpy()
    near = np.where(np.isnan(gap), np.nan, closeness(np.where(gap > 0, gap, 1e9), v / 3.6, alpha))
    x = {"v": np.minimum(v / 150, 1), "a": np.minimum(np.abs(d["accel"].to_numpy(float)) / 5, 1), "g": np.sqrt(near),
         "l": np.minimum(np.abs(d["wave_m"].to_numpy(float)) / 1.5, 1)}
    return pd.DataFrame({f"{k}{p}": x[k] ** p for k, ps in POWERS.items() for p in ps}, index=d.index)


def windows(d):
    d = d[d["speed_kmh"] >= 5]
    g = powers(d).groupby([d["vid"], (d["t"] // 10).astype(int)])
    w = g.mean()[g.size() >= 8].reset_index("t", drop=True)
    return w.join(d.groupby("vid")[["group", "label"]].first())


def load():
    real = pd.read_csv(clean_table("uah"))
    simulated = pd.read_csv(clean_table("planted"))
    seed, random = simulated.groupby("vid")["group"].first(), np.random.default_rng(0)
    cars = np.r_[random.choice(seed[seed <= 6].index, 4000, replace=False),
                 random.choice(seed[seed >= 7].index, 3000, replace=False)]
    w = windows(simulated[simulated["vid"].isin(cars)])
    return windows(real[real["label"].isin(["normal", "aggressive"])]), w[w["group"] <= 6], w[w["group"] >= 7]


def highd_tracks(number=20000):
    """mean terms of the first half of a track, and whether the rule is broken for at least half of the second half"""
    d = pd.read_csv(clean_table("highd"))
    d = halves(d[d["vid"].isin(pd.Series(d["vid"].unique()).sample(number, random_state=0))])
    first = d["k"] < d["n"] // 2
    x = powers(d)[first].groupby(d["vid"][first]).mean()
    return x, (breaks_rule(d)[~first].groupby(d["vid"][~first]).mean() >= 0.5).reindex(x.index).to_numpy()


def between(w, positive, negative):
    w = w[w["label"].isin([positive, negative])]
    return w, (w["label"] == positive).to_numpy()


def aucs(w, y, shapes, sets=SETS):
    return auc_of_columns(weighted_scores(w[shapes].to_numpy(float), sets), y)


def one_shape(p):
    """a combination of powers with its best weights, judged on drivers and seeds that did not choose them"""
    real, fit, test, tracks = SHARED["data"]
    s = [f"{k}{q}" for k, q in zip(POWERS, p)]
    simulated = [aucs(*between(fit, *pair), s) for pair in (("aggressive", "normal"), ("normal", "conservative"))]
    w, y = between(real, "aggressive", "normal")
    best = SETS[[int(np.nanargmax(np.sum([aucs(w, y, s), *simulated], 0)))]]
    driver, unseen = w["group"].to_numpy(), []
    for d in np.unique(driver):
        out = driver == d
        i = int(np.nanargmax(np.sum([aucs(w[~out], y[~out], s), *simulated], 0)))
        unseen.append(aucs(w[out], y[out], s, SETS[[i]])[0])
    tests = {"uah_unseen_driver": np.mean(unseen),
             "simulated_aggressive": aucs(*between(test, "aggressive", "normal"), s, best)[0],
             "simulated_conservative": aucs(*between(test, "normal", "conservative"), s, best)[0],
             "highd_rule": aucs(*tracks, s, best)[0]}
    return {"speed": p[0], "acceleration": p[1], "closeness": p[2], "lane offset": p[3],
            "weights": " / ".join(f"{x:.2f}" for x in best[0]), **tests, "mean": np.mean(list(tests.values()))}


def shapes(*tables):
    SHARED["data"] = tables
    with get_context("fork").Pool(4) as pool:
        rows = pool.map(one_shape, itertools.product(*POWERS.values()), chunksize=1)
    d = pd.DataFrame(rows).sort_values("mean", ascending=False)
    d.to_csv(result("index_shapes.csv"), index=False, float_format="%.4f")
    print(d.round(3).to_string(index=False), "\n")
    print("mean over the other powers:\n", d.groupby("speed")[["uah_unseen_driver", "highd_rule", "mean"]].mean().round(3), "\n")


def weights(real, fit):
    names = ["speed", "acceleration", "closeness", "lane offset"]
    w, y = between(real, "aggressive", "normal")
    d = pd.DataFrame(SETS, columns=names)
    d["uah"] = aucs(w, y, CHOSEN)
    d["simulated_aggressive"] = aucs(*between(fit, "aggressive", "normal"), CHOSEN)
    d["simulated_conservative"] = aucs(*between(fit, "normal", "conservative"), CHOSEN)
    simulated = d[["simulated_aggressive", "simulated_conservative"]].sum(axis=1)
    d["mean"] = (d["uah"] + simulated) / 3
    d.to_csv(result("index_weights.csv"), index=False, float_format="%.4f")

    def row(share):
        return int(np.argmin(np.abs(SETS - np.asarray(share)).sum(1)))

    table = {"Closeness only": row((0, 0, 1, 0)), "Equal weights": row((0.25,) * 4), "Best for UAH": d["uah"].idxmax(),
             "Best in simulation": simulated.idxmax(), "Chosen": row(WEIGHTS)}
    table = d.loc[list(table.values())].assign(set=list(table))[["set", *d.columns]]
    table.to_csv(result("index_weights_table.csv"), index=False, float_format="%.4f")
    print(table.round(3).to_string(index=False))
    print(f"\nsets within 0.01 of the best: {(d['mean'] > d['mean'].max() - 0.01).sum()} of {len(d)}\n")

    driver, rows = w["group"].to_numpy(), []
    for k in np.unique(driver):
        mean = (aucs(w[driver != k], y[driver != k], CHOSEN) + simulated) / 3
        rows.append([k, *SETS[int(np.nanargmax(mean))], np.nanmax(mean)])
    rows = pd.DataFrame(rows, columns=["driver_left_out", *names, "mean"])
    rows.to_csv(result("index_weights_without_driver.csv"), index=False, float_format="%.4f")
    print(rows.round(3).to_string(index=False))


def main():
    real, fit, test = load()
    weights(real, fit)
    shapes(real, fit, test, highd_tracks())


if __name__ == "__main__":
    main()
