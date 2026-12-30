"""
Every constant of the index and of AI_opt, changed one at a time (Section III.A of the paper).

    python scripts/index_constants.py

UAH windows of 60 s, every driver held out in turn, cut off at equal errors on the training drivers.
"nested" chooses the value on the five other drivers, so that the choice does not flatter the result.
Writes results/index_constants.csv and results/index_constants_nested.csv.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from model.ai_opt import CONSTANTS, held_out, inputs, plain_index, uah_windows  # noqa: E402
from model.statistics import auc, balanced_accuracy  # noqa: E402
from paths import result  # noqa: E402

INDEX = {"speed scale": [100, 120, 130, 150, 180, "limit"], "speed power": [1, 2, 3, 4], "acceleration scale": [2, 3.4, 5, 8],
         "acceleration power": [0.5, 1, 2], "gap scale": [30, 50, 75, 100], "headway scale": [2, 3, 4, 6],
         "alpha": [0, 0.25, 0.5, 0.75, 1], "lane scale": [0.6, 0.85, 1.0, 1.5, 2.0]}
AI_OPT_ONLY = {"over the limit": [0.0, 0.05, 0.10, 0.15, 0.20, 0.30], "short headway": [0.4, 0.5, 0.54, 0.7, 0.9, 1.0],
               "hard brake": [0.10, 0.15, 0.19, 0.25, 0.30, 0.35], "hard acceleration": [0.08, 0.12, 0.20, 0.30],
               "memory": [60, 150, 300, 600, 1200], "penalty": [1e-3, 1e-2, 1e-1]}


def main():
    windows, trips = uah_windows()
    y, driver = (windows["label"] == "aggressive").to_numpy(), windows["driver"].to_numpy()
    rows, nested = [], []
    for name, values in {**INDEX, **AI_OPT_ONLY}.items():
        x = {v: inputs(windows, trips, {**CONSTANTS, name: v}) for v in values}
        for model in ("index", "AI_opt") if name in INDEX else ("AI_opt",):
            def judge(v, use=None):
                penalty = v if name == "penalty" else CONSTANTS["penalty"]
                return held_out(plain_index(x[v]) if model == "index" else x[v], y, driver, penalty, use)

            judged = {v: judge(v) for v in values}
            for v, (score, label) in judged.items():
                rows.append({"constant": name, "model": model, "value": v, "used": v == CONSTANTS[name],
                             "balanced_accuracy": balanced_accuracy(label, y), "auc": auc(score, y)})
            label, chosen = np.zeros(len(y), bool), []
            for d in np.unique(driver):
                others = driver != d
                best = max(values, key=lambda v: balanced_accuracy(judge(v, others)[1][others], y[others]))
                chosen.append(best)
                label[~others] = judged[best][1][~others]
            nested.append({"constant": name, "model": model, "used": CONSTANTS[name],
                           "balanced_accuracy_used": balanced_accuracy(judged[CONSTANTS[name]][1], y),
                           "balanced_accuracy_nested": balanced_accuracy(label, y), "chosen": " ".join(map(str, chosen))})
    rows, nested = pd.DataFrame(rows), pd.DataFrame(nested)
    rows.to_csv(result("index_constants.csv"), index=False, float_format="%.4f")
    nested.to_csv(result("index_constants_nested.csv"), index=False, float_format="%.4f")
    print(rows.round(3).to_string(index=False), "\n")
    print(nested.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
