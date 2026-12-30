"""
Sections IV.B to IV.D: the transfer model on simulated roads of three countries and on the real UAH drivers.

    python scripts/transfer_model.py

Every car is judged once from its first two minutes of movement. Seeds 0 to 4 are used for fitting, 5 and 6 for choosing
between variants and 15 to 19 for the results. Ground truth: the planted driver type, on UAH the instruction.

    L0   American model and cut off, unchanged
    L1   inputs relative to the local traffic (no labels needed)
    L2   L1 with a cut off placed on labelled local drivers
    L3   L2 with weights fitted on American and local drivers together, both countries with the same total weight

Writes results/transfer_levels.csv            every road and level, also for the plain index
       results/transfer_levels_choice.csv     the same on the seeds used for choosing
       results/transfer_labelled_drivers.csv  L2 with a cut off from only 10 to 200 labelled local drivers
       results/transfer_real_drivers.csv      simulated and real drivers: full model, plain index, short headway alone
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from complete_model.data import NAMES  # noqa: E402
from model import transfer  # noqa: E402
from model.statistics import auc, balanced_accuracy, cut_off_best_accuracy  # noqa: E402
from model.transfer import CHOICE, FINAL, FIT, INPUTS  # noqa: E402
from paths import result  # noqa: E402

VALUES = 197                                 # cut offs that are tried


def cut_off(score, aggressive):
    return cut_off_best_accuracy(np.asarray(score), np.asarray(aggressive), VALUES)


def save(rows, name):
    d = pd.DataFrame(rows)
    d.to_csv(result(name), index=False, float_format="%.4f")
    print(d.round(3).to_string(index=False), "\n")


def levels(cars, x, american):
    """all levels on every road; returns the score of the American model with relative inputs"""
    y, seed = cars["aggressive"].to_numpy(), cars["group"].astype(int)
    fitting = seed.isin(FIT).to_numpy()
    place = cars["road"] + "|" + cars["class"]
    middle = cars[fitting].groupby(place[fitting])[INPUTS].median().loc[place].to_numpy()
    raw = cars[INPUTS].fillna(pd.DataFrame(middle, index=cars.index, columns=INPUTS)).fillna(0).to_numpy()
    rel = x[INPUTS].to_numpy()
    first = transfer.log_odds(transfer.fit(raw[american], y[american]), raw)
    second = transfer.log_odds(transfer.fit(rel[american], y[american]), rel)
    rows = []
    for road in np.unique(cars["road"]):
        here = (cars["road"] == road).to_numpy()
        local = here & fitting
        refitted = second
        if transfer.country(road) != "US":
            both = american | local
            refitted = transfer.log_odds(transfer.fit(rel[both], y[both], cars["country"].to_numpy()[both]), rel)
        for model, level, score, source in (
                ("index", "L0", cars["index"].to_numpy(), american), ("index", "L1", x["index"].to_numpy(), american),
                ("index", "L2", x["index"].to_numpy(), local), ("transfer", "L0", first, american),
                ("transfer", "L1", second, american), ("transfer", "L2", second, local), ("transfer", "L3", refitted, local)):
            cut = cut_off(score[source], y[source])
            for part, seeds in (("choice", CHOICE), ("final", FINAL)):
                new = here & seed.isin(seeds).to_numpy()
                rows.append({"road": NAMES[road], "country": transfer.country(road),
                             "model": model, "level": level, "seeds": part,
                             "cars": new.sum(), "auc": auc(score[new], y[new]),
                             "balanced_accuracy": balanced_accuracy(score[new] > cut, y[new])})
    save([r for r in rows if r["seeds"] == "choice"], "transfer_levels_choice.csv")
    save([r for r in rows if r["seeds"] == "final"], "transfer_levels.csv")
    return second


def labelled_drivers(cars, score):
    """accuracy with a cut off from n labelled local drivers, half of them aggressive, drawn 500 times"""
    y, seed, random, rows = cars["aggressive"].to_numpy(), cars["group"].astype(int), np.random.default_rng(0), []
    for road in np.unique(cars.loc[cars["country"] != "US", "road"]):
        here = (cars["road"] == road).to_numpy()
        local, new = np.flatnonzero(here & seed.isin(FIT)), here & seed.isin(FINAL).to_numpy()
        for n in (10, 20, 50, 100, 200):
            got = []
            for _ in range(500):
                i = np.r_[random.choice(local[y[local]], n // 2, replace=False),
                          random.choice(local[~y[local]], n // 2, replace=False)]
                got.append(balanced_accuracy(score[new] > cut_off(score[i], y[i]), y[new]))
            low, high = np.percentile(got, [5, 95])
            rows.append({"road": NAMES[road], "labelled_drivers": n, "balanced_accuracy": np.mean(got), "low": low, "high": high})
    save(rows, "transfer_labelled_drivers.csv")


def real_drivers(cars, x, american):
    """the American model, the plain index and one input alone, on new simulated drivers and on UAH"""
    y, pieces = cars["aggressive"].to_numpy(), transfer.uah_pieces()
    new = (cars["country"] == "US").to_numpy() & cars["group"].astype(int).isin(FINAL).to_numpy()
    weights = transfer.fit(x[INPUTS][american], y[american])
    z, driver = pieces["aggressive"].to_numpy(), pieces["group"].to_numpy()
    of_driver = {}                           # every driver relative to the five others
    for d in np.unique(driver):
        of_driver[d] = transfer.log_odds(weights, transfer.relative(pieces, driver != d)[INPUTS])
    rows = []
    for name, simulated, real in (
            ("transfer model", transfer.log_odds(weights, x[INPUTS]), of_driver),
            ("plain index", cars["index"].to_numpy(), {d: pieces["index"].to_numpy() for d in of_driver}),
            ("following time below 1 s alone", cars["h"].to_numpy(), {d: pieces["h"].to_numpy() for d in of_driver})):
        label, held_out = np.zeros(len(z), bool), np.zeros(len(z))
        for d, s in real.items():
            held_out[driver == d] = s[driver == d]
            label[driver == d] = s[driver == d] > cut_off(s[driver != d], z[driver != d])
        rows.append({"score": name, "simulated_cars": new.sum(),
                     "simulated_balanced_accuracy":
                         balanced_accuracy(simulated[new] > cut_off(simulated[american], y[american]), y[new]),
                     "uah_pieces": len(z), "uah_auc": auc(held_out, z), "uah_balanced_accuracy": balanced_accuracy(label, z)})
    save(rows, "transfer_real_drivers.csv")


def main():
    cars = transfer.simulated_cars()
    fitting = cars["group"].astype(int).isin(FIT)
    american = (fitting & (cars["country"] == "US")).to_numpy()
    x = transfer.relative(cars, fitting)
    labelled_drivers(cars, levels(cars, x, american))
    real_drivers(cars, x, american)


if __name__ == "__main__":
    main()
