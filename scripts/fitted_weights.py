"""
The fitted weights of the complete model, one column per place (Section VI.E).

    python scripts/fitted_weights.py

The weights apply to inputs relative to the local traffic: distance from the local median in units of the local
interquartile range. The log odds of "aggressive" are the start plus the sum of weight times input. For UAH there is one
set per driver, fitted on the five others.

Writes results/complete_model_weights.csv.
"""
import os
import sys
import warnings

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from complete_model import data, fit  # noqa: E402
from complete_model.inputs import COMPLETE, INPUTS  # noqa: E402
from paths import result  # noqa: E402
from train_agents import simulated_us  # noqa: E402


def main():
    places = data.simulated_places(unseen=False)
    simulated = simulated_us(places)
    weights = {name: fit.fit_complete(simulated, place["fit"], COMPLETE) for name, place in places.items()}
    places.clear()
    weights.update({n: fit.fit_complete(simulated, p["fit"], COMPLETE) for n, p in data.uah_places().items()})
    for name in data.RECORDINGS:
        weights[name] = fit.fit_complete(simulated, data.recorded_place(name)["fit"], COMPLETE)
    table = pd.DataFrame({data.NAMES[n]: w for n, w in weights.items()}, index=["start"] + INPUTS).rename_axis("input").round(4)
    table.to_csv(result("complete_model_weights.csv"))
    print(table.round(2).to_string())


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main()
