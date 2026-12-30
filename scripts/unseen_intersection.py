"""
Section IV.G: both final models on the intersection in Braunschweig, which no choice of the project had used.

    python scripts/unseen_intersection.py

Half of the 15 minute blocks gives the labelled local cars, the other half is the test. The models are also tested with
the weights fitted on inD. Ground truth: rule broken in the second half of the track.

Writes results/unseen_intersection.csv: balanced accuracy with a 95% interval from 2,000 resamplings of the blocks.
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from complete_model import data  # noqa: E402
from complete_model.fit import balanced_accuracy  # noqa: E402
from evaluate_complete_model import SHARED, score  # noqa: E402
from paths import result  # noqa: E402
from train_agents import simulated_us  # noqa: E402

MODELS = ("complete", "agent", "simple limit", "complete, one minute")


def interval(right, aggressive, block, random):
    """right: share of correct labels per car; whole blocks are drawn again"""
    names = np.unique(block)
    sums = np.array([[(right * (aggressive == k))[block == b].sum() for k in (True, False)]
                     + [((aggressive == k) & (block == b)).sum() for k in (True, False)] for b in names])
    drawn = [sums[random.integers(len(names), size=len(names))].sum(0) for _ in range(2000)]
    return np.percentile([50 * (d[0] / d[2] + d[1] / d[3]) for d in drawn], [2.5, 97.5])


def main():
    SHARED["us"] = simulated_us(data.simulated_places(unseen=False))
    here = data.recorded_place("braunschweig")
    test, random, rows = here["test"], np.random.default_rng(0), []
    for weights, place in (("local", here), ("inD", data.recorded_place("ind"))):
        cars = score(("braunschweig", test, place))
        for model in MODELS:
            c = cars[cars["model"] == model]
            labels = [g["label"].to_numpy(bool) for _, g in c.groupby("seed")]
            low, high = interval(np.mean([k == test["aggressive"] for k in labels], 0), test["aggressive"], test["group"], random)
            rows.append({"weights": weights, "model": model,
                         "balanced_accuracy": np.mean([balanced_accuracy(k, test["aggressive"]) for k in labels]),
                         "low": low, "high": high, "seconds": c["seconds"].mean(), "cars": len(test["aggressive"]),
                         "rule_breakers": test["aggressive"].sum()})
    out = pd.DataFrame(rows)
    out.to_csv(result("unseen_intersection.csv"), index=False, float_format="%.4f")
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main()
