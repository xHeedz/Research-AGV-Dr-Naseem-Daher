"""
Section IV.A: the index of whole UAH motorway trips, split into the points of its four terms.

    python scripts/example_trips.py

The paper compares the aggressive and the normal motorway trip of driver D2. Writes results/example_trips.csv.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from model.final_index import WEIGHTS  # noqa: E402
from model.ai_opt import CONSTANTS, terms  # noqa: E402
from paths import clean_table, result  # noqa: E402

TERMS = ["speed", "acceleration", "closeness", "lane offset"]


def main():
    d = pd.read_csv(clean_table("uah"))
    d = d[(d["scenario"] == "motorway") & d["label"].isin(["aggressive", "normal"])]
    rows = []
    for (driver, label, _), trip in d.groupby(["group", "label", "vid"]):
        mean = np.nanmean(terms({c: trip[c].to_numpy(float) for c in ("speed_kmh", "accel", "gap_m", "wave_m", "speed_limit_kmh")},
                                CONSTANTS), axis=0)
        known = ~np.isnan(mean)
        points = 100 * WEIGHTS * np.nan_to_num(mean) / WEIGHTS[known].sum()
        rows.append({"driver": driver, "instruction": label, "index": points.sum(), **dict(zip(TERMS, points))})
    out = pd.DataFrame(rows)
    out.to_csv(result("example_trips.csv"), index=False, float_format="%.4f")
    print(out.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
