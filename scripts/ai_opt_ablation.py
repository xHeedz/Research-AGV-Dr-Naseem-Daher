"""
Ablation and sensitivity of AI_opt (Dr. Daher, 25 Nov: remove one part at a time; parametric sensitivity).

    python scripts/ai_opt_ablation.py

Same windows, inputs and logistic fit (every UAH driver held out in turn) as scripts/ai_opt_brake_threshold.py:
KAN terms (speed, accel, gap, lane) over the last 60 s, KAN score of a 5 min memory, DriveSafe cues (share of seconds
over 15% of the limit, share under 0.5 s headway, harsh brakes > 0.19 g, harsh accelerations > 0.12 g).
Ablation: drop one input (or one group) and refit. Sensitivity: memory time constant, speed power.
Reports AUC and balanced accuracy (threshold chosen on the training drivers, applied to the held out driver).
Outputs data/ai_opt_ablation.csv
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
W = np.array([0.40, 0.10, 0.40, 0.10])
TAUS = [60, 150, 300, 600, 1200]
POWERS = [1, 2, 3]


def kan_score(T):
    k = ~np.isnan(T)
    return 100 * (np.where(k, T, 0) @ W) / np.maximum(k @ W, 1e-9)


def features(w, u, power):
    v = u["speed_kmh"] / 3.6
    thw = np.where(u["gap_m"] > 0, u["gap_m"] / v.clip(lower=0.5), np.inf)
    T_all = np.c_[(u["speed_kmh"] / 150).clip(upper=1) ** power, (u["accel"].abs() / 5).clip(upper=1),
                  u["t_prox2"], u["t_wave"]]
    o15 = (u["speed_kmh"] > 1.15 * u["speed_limit_kmh"]).astype(float).where(u["speed_limit_kmh"] > 0).to_numpy()
    h05 = (thw < 0.5).astype(float)
    feats = []
    for trip, g in w.groupby("trip"):
        idx = np.where((u["vid"] == trip).to_numpy())[0]
        idx = idx[np.argsort(u["t"].to_numpy()[idx])]
        t, T, acc = u["t"].to_numpy()[idx], T_all[idx], u["accel"].to_numpy(float)[idx]
        for i, end in zip(g.index, g["end"]):
            m = (t > end - 60) & (t <= end)
            past = t <= end
            r = {"i": i, "o15": np.nanmean(o15[idx][m]) if m.any() else np.nan, "h05": h05[idx][m].mean(),
                 "brake": float(np.sum(acc[m] < -0.19 * G)), "accel_ev": float(np.sum(acc[m] > 0.12 * G))}
            r.update({k: x for k, x in zip(("speed", "accel", "gap", "lane"), np.nanmean(T[m], axis=0))})
            X = T[past]
            k = ~np.isnan(X)
            for tau in TAUS:
                wt = np.exp(-(end - t[past]) / tau)[:, None]
                r[f"mem{tau}"] = kan_score((np.where(k, X, 0) * wt).sum(0) / np.maximum((k * wt).sum(0), 1e-9))
            feats.append(r)
    return w.join(pd.DataFrame(feats).set_index("i"))


def evaluate(w, cols):
    y = (w["label"] == "aggressive").to_numpy()
    X = np.nan_to_num(w[cols].to_numpy(float))
    s, pred = np.zeros(len(w)), np.zeros(len(w), bool)
    for d in w["driver"].unique():
        te = (w["driver"] == d).to_numpy()
        s[te] = logistic(X[~te], y[~te].astype(float), X[te])
        st = logistic(X[~te], y[~te].astype(float), X[~te])
        yt = y[~te]
        cand = np.quantile(st, np.linspace(0.02, 0.98, 49))
        ba = [0.5 * ((st[yt] > c).mean() + (st[~yt] <= c).mean()) for c in cand]
        pred[te] = s[te] > cand[int(np.argmax(ba))]
    bal = 0.5 * (pred[y].mean() + (~pred[~y]).mean())
    return auc(s, y), bal


def main():
    w0 = pd.read_csv(os.path.join(DATA_DIR, "drivesafe_windows_fixed.csv"))
    u = per_second_terms(pd.read_csv(os.path.join(DATA_DIR, "clean", "uah.csv.gz")))
    KAN, CUES = ["speed", "accel", "gap", "lane"], ["o15", "h05", "brake", "accel_ev"]
    rows = []

    def run(kind, name, w, cols):
        a, b = evaluate(w, cols)
        rows.append({"kind": kind, "variant": name, "AUC": a, "balanced_accuracy": b})
        print(rows[-1], flush=True)

    w = features(w0, u, 3)
    full = KAN + ["mem300"] + CUES
    run("full", "AI_opt (all inputs)", w, full)
    names = {"speed": "speed term", "accel": "acceleration term", "gap": "gap term", "lane": "lane term",
             "mem300": "5 min memory", "o15": "over 15% of limit", "h05": "headway < 0.5 s",
             "brake": "harsh brakes", "accel_ev": "harsh accelerations"}
    for c in full:
        run("drop one", "without " + names[c], w, [x for x in full if x != c])
    run("drop group", "without all KAN terms", w, ["mem300"] + CUES)
    run("drop group", "without all DriveSafe cues", w, KAN + ["mem300"])
    run("drop group", "KAN terms only (no memory, no cues)", w, KAN)
    run("drop group", "DriveSafe cues only", w, CUES)
    for tau in TAUS:
        run("memory", f"memory time constant {tau} s", w, KAN + [f"mem{tau}"] + CUES)
    for p in POWERS:
        wp = w if p == 3 else features(w0, u, p)
        run("speed power", f"speed power v^{p}", wp, full)
    pd.DataFrame(rows).to_csv(os.path.join(DATA_DIR, "ai_opt_ablation.csv"), index=False)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main()
