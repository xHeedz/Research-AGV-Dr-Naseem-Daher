"""
Robustness of AI_opt and the plain formula to sensor noise on UAH (every driver held out, as in ai_opt_ablation.py).

    python scripts/ai_opt_noise.py

Gaussian noise added to the per second inputs before anything is computed:
  low: speed 1 km/h, acceleration 0.2 m/s^2, gap 5%, lateral 0.1 m
  medium: 3 km/h, 0.5 m/s^2, 15%, 0.2 m        high: 6 km/h, 1.0 m/s^2, 30%, 0.4 m
Outputs data/ai_opt_noise.csv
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
from ai_opt_ablation import evaluate, features  # noqa: E402

LEVELS = {"none": (0, 0, 0, 0), "low": (1, 0.2, 0.05, 0.1), "medium": (3, 0.5, 0.15, 0.2), "high": (6, 1.0, 0.30, 0.4)}


def main():
    w0 = pd.read_csv(os.path.join(DATA_DIR, "drivesafe_windows_fixed.csv"))
    raw = pd.read_csv(os.path.join(DATA_DIR, "clean", "uah.csv.gz"))
    rows = []
    for name, (sv, sa, sg, sl) in LEVELS.items():
        rng = np.random.default_rng(0)
        d = raw.copy()
        n = len(d)
        d["speed_kmh"] = (d["speed_kmh"] + rng.normal(0, sv, n)).clip(lower=0)
        d["accel"] = d["accel"] + rng.normal(0, sa, n)
        d["gap_m"] = np.where(d["gap_m"] > 0, d["gap_m"] * (1 + rng.normal(0, sg, n)).clip(0.05), d["gap_m"])
        d["wave_m"] = d["wave_m"] + rng.normal(0, sl, n)
        w = features(w0, per_second_terms(d), 2)
        w["formula"] = 100 * np.nansum(w[["speed", "accel", "gap", "lane"]].to_numpy() * [0.35, 0.15, 0.40, 0.10], 1)
        for model, cols in (("AI_opt", ["speed", "accel", "gap", "lane", "mem300", "o15", "h05", "brake", "accel_ev"]),
                            ("formula only", ["formula"])):
            a, b = evaluate(w, cols)
            rows.append({"noise": name, "model": model, "AUC": a, "balanced_accuracy": b})
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(DATA_DIR, "ai_opt_noise.csv"), index=False)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main()
