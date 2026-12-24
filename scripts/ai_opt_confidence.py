"""
How sure is the gap between AI_opt and DriveSafe, and what does a cut off per road do for the plain formula?

    python scripts/ai_opt_confidence.py

1. AI_opt (v^2), DriveSafe (last minute score and trip so far score) and the plain formula on the same UAH windows, every driver held out,
   threshold from the training drivers. Per driver results and a 95% interval from resampling whole trips (2000 times).
2. Plain formula on planted SUMO drivers: cut off from UAH, against a cut off fitted per road on seeds 0 to 6 and
   tested on seeds 7 to 9.
Outputs data/ai_opt_confidence.csv, data/ai_opt_per_driver.csv, data/formula_road_cutoffs.csv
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
from ai_opt_ablation import features  # noqa: E402
import ai_opt_generalize as gen  # noqa: E402

W = np.array([0.35, 0.15, 0.40, 0.10])


def best_cut(s, y):
    c = np.quantile(s, np.linspace(0.02, 0.98, 49))
    return c[int(np.argmax([0.5 * ((s[y] > x).mean() + (s[~y] <= x).mean()) for x in c]))]


def bal(p, y):
    return 0.5 * (p[y].mean() + (~p[~y]).mean())


def part1():
    w = pd.read_csv(os.path.join(DATA_DIR, "drivesafe_windows_fixed.csv"))
    u = per_second_terms(pd.read_csv(os.path.join(DATA_DIR, "clean", "uah.csv.gz")))
    w = features(w, u, 2).reset_index(drop=True)
    y = (w["label"] == "aggressive").to_numpy()
    T = w[["speed", "accel", "gap", "lane"]].to_numpy(float)
    k = ~np.isnan(T)
    raw = {"formula": 100 * (np.where(k, T, 0) * W).sum(1) / (k * W).sum(1)}
    raw["DriveSafe last minute"] = w["win_aggr"].to_numpy(float)
    raw["DriveSafe trip so far"] = w["ds_ratio_aggr"].to_numpy(float)
    X = np.nan_to_num(w[["speed", "accel", "gap", "lane", "mem300", "o15", "h05", "brake", "accel_ev"]].to_numpy(float))
    Xs = {"AI_opt": X, "AI_opt, no memory": np.delete(X, 4, axis=1)}
    pred = {n: np.zeros(len(w), bool) for n in [*Xs, *raw]}
    score = {**{n: np.zeros(len(w)) for n in Xs}, **raw}
    for d in w["driver"].unique():
        te = (w["driver"] == d).to_numpy()
        for n, Z in Xs.items():
            score[n][te] = logistic(Z[~te], y[~te].astype(float), Z[te])
            pred[n][te] = score[n][te] > best_cut(logistic(Z[~te], y[~te].astype(float), Z[~te]), y[~te])
        for n in raw:
            pred[n][te] = raw[n][te] > best_cut(raw[n][~te], y[~te])
    trips = w["trip"].to_numpy()
    names = {c: np.unique(trips[y == c]) for c in (True, False)}
    where = {t: np.flatnonzero(trips == t) for t in np.unique(trips)}
    rng = np.random.default_rng(0)
    boot = {n: [] for n in pred}
    bootauc = {n: [] for n in pred}
    for _ in range(2000):
        ix = np.concatenate([where[t] for c in names for t in rng.choice(names[c], len(names[c]))])
        for n in pred:
            boot[n].append(bal(pred[n][ix], y[ix]))
            bootauc[n].append(auc(score[n][ix], y[ix]))
    rows = []
    for n in pred:
        lo, hi = np.percentile(boot[n], [2.5, 97.5])
        alo, ahi = np.percentile(bootauc[n], [2.5, 97.5])
        rows.append({"model": n, "balanced_accuracy": bal(pred[n], y), "ba_low": lo, "ba_high": hi,
                     "AUC": auc(score[n], y), "auc_low": alo, "auc_high": ahi})
    for ref in ("DriveSafe last minute", "DriveSafe trip so far"):
        d1 = np.array(boot["AI_opt"]) - np.array(boot[ref])
        d2 = np.array(bootauc["AI_opt"]) - np.array(bootauc[ref])
        rows.append({"model": f"AI_opt minus {ref}", "balanced_accuracy": d1.mean(), "ba_low": np.percentile(d1, 2.5),
                     "ba_high": np.percentile(d1, 97.5), "AUC": d2.mean(), "auc_low": np.percentile(d2, 2.5),
                     "auc_high": np.percentile(d2, 97.5), "share_of_resamples_above_0": (d1 > 0).mean()})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(DATA_DIR, "ai_opt_confidence.csv"), index=False)
    print(out.round(3).to_string())
    per = pd.DataFrame([{"driver": d, "windows": int((w["driver"] == d).sum()),
                         **{n: bal(pred[n][(w["driver"] == d).to_numpy()], y[(w["driver"] == d).to_numpy()]) for n in pred}}
                        for d in sorted(w["driver"].unique())])
    per.to_csv(os.path.join(DATA_DIR, "ai_opt_per_driver.csv"), index=False)
    print(per.round(3).to_string())


def part2():
    u = pd.read_csv(os.path.join(DATA_DIR, "clean", "uah.csv.gz"))
    tr = gen.table(u[u["label"].isin(["aggressive", "normal"])], gen.sixty)
    cut_uah = gen.youden(tr["formula"].to_numpy(), (tr["label"] == "aggressive").to_numpy())
    rows = []
    for src, envs in (("planted", ("highway", "urban")), ("planted_de", ("autobahn",))):
        p = pd.read_csv(os.path.join(DATA_DIR, "clean", f"{src}.csv.gz"))
        p = p[p["label"].isin(["aggressive", "normal"])]
        for env in envs:
            q = p[(p["environment"] == env) | (p["scenario"].astype(str).str.startswith(env))]
            seed = q["group"].astype(int)
            a, b = gen.table(q[seed <= 6], gen.sixty), gen.table(q[seed >= 7], gen.sixty)
            ya, yb = (a["label"] == "aggressive").to_numpy(), (b["label"] == "aggressive").to_numpy()
            cut = gen.youden(a["formula"].to_numpy(), ya)
            s = b["formula"].to_numpy()
            rows.append({"road": env, "test_windows": len(b), "AUC": auc(s, yb), "cut_uah": cut_uah,
                         "balanced_accuracy_cut_uah": bal(s > cut_uah, yb), "cut_road": cut,
                         "balanced_accuracy_cut_road": bal(s > cut, yb)})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(DATA_DIR, "formula_road_cutoffs.csv"), index=False)
    print(out.round(3).to_string())


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    part1()
    part2()
