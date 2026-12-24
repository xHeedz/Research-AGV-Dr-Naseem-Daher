"""
AI_opt with different harsh braking / acceleration thresholds (DriveSafe uses 0.19 g / 0.12 g).

    python scripts/ai_opt_brake_threshold.py

Same windows, inputs and logistic fit (every UAH driver held out in turn) as the AI_opt result of 16 Nov
(data/happy_medium_kan.csv): KAN terms with 5 min memory, share over 15% of the limit, share under 0.5 s headway,
harsh brakes and harsh accelerations per window. Only the event thresholds change.
Outputs data/ai_opt_brake_threshold.csv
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
from drivesafe_compare import auc, logistic  # noqa: E402

G = 9.81
SETTINGS = [(0.19, 0.12), (0.11, 0.10), (0.08, 0.08), (0.05, 0.05)]       # (brake, accel) in g
W = np.array([0.40, 0.10, 0.40, 0.10])


def kan_score(T):
    k = ~np.isnan(T)
    return 100 * (np.where(k, T, 0) @ W) / np.maximum(k @ W, 1e-9)


def main():
    w = pd.read_csv(os.path.join(DATA_DIR, "drivesafe_windows_fixed.csv"))
    u = per_second_terms(pd.read_csv(os.path.join(DATA_DIR, "clean", "uah.csv.gz")))
    v = u["speed_kmh"] / 3.6
    thw = np.where(u["gap_m"] > 0, u["gap_m"] / v.clip(lower=0.5), np.inf)
    u["T"] = list(np.c_[(u["speed_kmh"] / 150).clip(upper=1) ** 3, (u["accel"].abs() / 5).clip(upper=1),
                        u["t_prox2"], u["t_wave"]])
    u["o15"] = (u["speed_kmh"] > 1.15 * u["speed_limit_kmh"]).astype(float).where(u["speed_limit_kmh"] > 0)
    u["h05"] = (thw < 0.5).astype(float)
    feats = []
    for trip, g in w.groupby("trip"):
        p = u[u["vid"] == trip].sort_values("t")
        t, T, acc = p["t"].to_numpy(), np.vstack(p["T"].to_numpy()), p["accel"].to_numpy(float)
        for i, end in zip(g.index, g["end"]):
            m = (t > end - 60) & (t <= end)
            past = t <= end
            wt = np.exp(-(end - t[past]) / 300.0)
            X = T[past]
            k = ~np.isnan(X)
            mem = (np.where(k, X, 0) * wt[:, None]).sum(0) / np.maximum((k * wt[:, None]).sum(0), 1e-9)
            r = {"i": i, "o15": np.nanmean(p["o15"].to_numpy()[m]) if m.any() else np.nan, "h05": p["h05"].to_numpy()[m].mean()}
            r.update({f"k{j}": x for j, x in enumerate(np.nanmean(T[m], axis=0))})
            r["mem"] = kan_score(mem)
            for b, a in SETTINGS:
                r[f"brake_{b}"] = float(np.sum(acc[m] < -b * G))
                r[f"accel_{a}"] = float(np.sum(acc[m] > a * G))
            feats.append(r)
    w = w.join(pd.DataFrame(feats).set_index("i"))
    y = (w["label"] == "aggressive").to_numpy()
    rows = []
    for b, a in SETTINGS:
        cols = ["k0", "k1", "k2", "k3", "o15", "h05", f"brake_{b}", f"accel_{a}", "mem"]
        X = np.nan_to_num(w[cols].to_numpy(float))
        s = np.zeros(len(w))
        for d in w["driver"].unique():
            te = (w["driver"] == d).to_numpy()
            s[te] = logistic(X[~te], y[~te].astype(float), X[te])
        rows.append({"brake_g": b, "accel_g": a, "AI_opt_AUC": auc(s, y),
                     "brake_cue_alone_AUC": auc(w[f"brake_{b}"], y)})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(DATA_DIR, "ai_opt_brake_threshold.csv"), index=False)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main()
