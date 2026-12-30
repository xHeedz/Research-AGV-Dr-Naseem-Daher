"""
Section VI.F: what the complete model reports for a car, and Section VI.E: boosted trees on the same inputs.

    python scripts/car_reports.py

A report holds the score 100 p, the side of the cut off at 50, the chance that the car breaks the rule later (share of
rule breakers among fitting cars with a similar score) and the part of every input in the log odds. A score close to the
cut off is marked "unsure". The band is the narrowest that leaves 86% balanced accuracy outside it on the fitting cars,
and holds at most half of them. Ground truth: rule broken in the second half of the track.

Writes results/reports.csv         band, accuracy outside and inside it, and error of the chance, for every place
       results/report_example.csv  the report of one test car in Delhi
       results/boosted_trees.csv   complete model and boosted trees on the fitting cars, cross fitted
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from complete_model import data, fit  # noqa: E402
from complete_model.fit import balanced_accuracy  # noqa: E402
from complete_model.inputs import COMPLETE, INPUTS  # noqa: E402
from paths import result  # noqa: E402
from train_agents import simulated_us  # noqa: E402

PLACES, TARGET, EXAMPLE_SCORE = ("highd", "exid", "ind", "round", "india_drone"), 86.0, 63.0


def parts(cars, repeat=0):
    """fold of every fitting car: groups of recordings stay together, or single cars where there are few recordings"""
    y, group = cars["aggressive"], cars["group"]
    fold = np.zeros(len(y), int)
    if len(np.unique(group)) > 4:
        for k, (_, test) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=repeat).split(y, y, group)):
            fold[test] = k
        return fold
    random = np.random.default_rng(0)
    for c in (False, True):
        i = np.flatnonzero(y == c)
        fold[i] = random.permutation(len(i)) % 5
    return fold


def cross_fitted(simulated, cars):
    odds, fold = np.zeros(len(cars["aggressive"])), parts(cars)
    for k in np.unique(fold):
        out = fold == k
        w = fit.fit_complete(simulated, data.take(cars, ~out), COMPLETE)
        odds[out] = fit.log_odds(w, fit.last_second(data.take(cars, out)), COMPLETE)
    return odds


def unsure_band(odds, y):
    """half width of the band in log odds"""
    size = np.abs(odds)
    for share in np.arange(1, 0.49, -0.05):
        limit = np.quantile(size, 1 - share)
        clear = size >= limit
        if balanced_accuracy(odds[clear] > 0, y[clear]) >= TARGET:
            return 0.0 if share > 0.999 else limit
    return np.quantile(size, 0.5)


def boosted_trees(cars):
    """mean balanced accuracy of three repetitions, cross fitted"""
    x, y, scores = fit.last_second(cars), cars["aggressive"], []
    for repeat in range(3):
        p, fold = np.zeros(len(y)), parts(cars, repeat)
        for k in np.unique(fold):
            out = fold == k
            share = y[~out].mean()
            trees = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=8, l2_regularization=1.0,
                                                   random_state=repeat)
            trees.fit(x[~out], y[~out], sample_weight=np.where(y[~out], 0.5 / share, 0.5 / (1 - share)))
            p[out] = trees.predict_proba(x[out])[:, 1]
        scores.append(balanced_accuracy(p > 0.5, y))
    return np.mean(scores)


def main():
    simulated = simulated_us(data.simulated_places(unseen=False))
    reports, trees = [], []
    for name in PLACES:
        place = data.recorded_place(name)
        cars, test, y = place["fit"], place["test"], place["test"]["aggressive"]
        known = cross_fitted(simulated, cars)
        limit = unsure_band(known, cars["aggressive"])
        chance_of = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(known, cars["aggressive"])
        w, x = fit.fit_complete(simulated, cars, COMPLETE), fit.last_second(test)
        odds = fit.log_odds(w, x, COMPLETE)
        chance, score, unsure = chance_of.predict(odds), 100 / (1 + np.exp(-odds)), np.abs(odds) < limit
        tenth = pd.qcut(pd.Series(odds).rank(method="first"), 10, labels=False)
        mean = pd.DataFrame({"chance": chance, "broken": y}).groupby(tenth).mean()
        inside = balanced_accuracy(odds[unsure] > 0, y[unsure]) if unsure.any() else np.nan
        reports.append({"place": data.NAMES[name], "balanced_accuracy": balanced_accuracy(odds > 0, y),
                        "band_low": 100 / (1 + np.exp(limit)),
                        "band_high": 100 / (1 + np.exp(-limit)), "unsure_share": unsure.mean(),
                        "accuracy_outside": balanced_accuracy(odds[~unsure] > 0, y[~unsure]), "accuracy_inside": inside,
                        "error_of_chance_points": 100 * (mean["chance"] - mean["broken"]).abs().mean(),
                        "rule_breakers": y.mean()})
        print(pd.Series(reports[-1]).to_string(), "\n", flush=True)
        if name in ("round", "india_drone"):
            trees.append({"place": data.NAMES[name], "complete_model": balanced_accuracy(known > 0, cars["aggressive"]),
                          "boosted_trees": boosted_trees(cars)})
        if name == "india_drone":            # the example of the paper: watched for 10 s, label and later behaviour agree
            possible = np.flatnonzero((test["seconds"] == 10) & y & (odds > 0))
            i = possible[np.abs(score[possible] - EXAMPLE_SCORE).argmin()]
            rows = [("start, a car with median inputs", w[0]), *zip(INPUTS, w[1:] * x[i]),
                    ("log odds", odds[i]), ("score", score[i]),
                    ("chance in percent", 100 * chance[i]), ("broke the rule later", int(y[i]))]
            example = pd.DataFrame(rows, columns=["part", "value"])
    for d, name in ((pd.DataFrame(reports), "reports.csv"), (example, "report_example.csv"),
                    (pd.DataFrame(trees), "boosted_trees.csv")):
        d.to_csv(result(name), index=False, float_format="%.4f")
        print(d.round(3).to_string(index=False), "\n")


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main()
