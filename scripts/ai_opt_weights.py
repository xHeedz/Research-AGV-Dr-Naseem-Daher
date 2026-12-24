"""
Weights of AI_opt fitted on all six UAH drivers (for the notation in the report; every reported accuracy is with
the driver held out). Standardized: effect of one standard deviation of the input.
    python scripts/ai_opt_weights.py      -> data/ai_opt_weights.csv
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA_DIR  # noqa: E402
from datasets.windows import per_second_terms  # noqa: E402
from drivesafe_compare import logistic  # noqa: E402
from ai_opt_ablation import features  # noqa: E402

warnings.simplefilter("ignore")
w = pd.read_csv(os.path.join(DATA_DIR, "drivesafe_windows_fixed.csv"))
u = per_second_terms(pd.read_csv(os.path.join(DATA_DIR, "clean", "uah.csv.gz")))
w = features(w, u, 2).reset_index(drop=True)
y = (w["label"] == "aggressive").to_numpy(float)
cols = ["speed", "accel", "gap", "lane", "mem300", "o15", "h05", "brake", "accel_ev"]
X = np.nan_to_num(w[cols].to_numpy(float))
d = np.where(w["driver"].to_numpy()[:, None] == np.array(sorted(w["driver"].unique())), 1, 0)
mu, sd = X.mean(0), X.std(0) + 1e-9
probe = np.vstack([mu, mu + np.diag(sd)])


def coef(m):
    """standardized weights on the scale of the full data set"""
    s = logistic(X[m], y[m], probe)
    return np.r_[s[0], s[1:] - s[0]]


allc = coef(np.ones(len(X), bool))
folds = np.array([coef(d[:, j] == 0) for j in range(d.shape[1])])
out = pd.DataFrame({"input": ["intercept"] + cols, "weight": allc, "lowest_fold": folds.min(0), "highest_fold": folds.max(0),
                    "mean": np.r_[np.nan, mu], "sd": np.r_[np.nan, sd]})
out.to_csv(os.path.join(DATA_DIR, "ai_opt_weights.csv"), index=False)
print(out.round(3).to_string(index=False))
