"""
Generalization of AI_opt: fit once on all UAH drivers (real), apply unchanged to data it never saw.

    python scripts/ai_opt_generalize.py

AI_opt inputs (scripts/ai_opt_ablation.py, final shapes v^2): KAN terms over the last 60 s, KAN score of a 5 min memory,
share over 15% of the limit, share under 0.5 s headway, harsh brakes (> 0.19 g) and harsh accelerations (> 0.12 g).
Cut off: Youden on UAH. Tests:
  SUMO planted drivers, true types (highway, urban, autobahn; seeds 7 to 9), 60 s windows every 30 s
  highD (real German, no labels): first half of each track predicts a broken rule in the second half
Compared with the plain formula (AI = 100 (0.35 v^2 + 0.15 a + 0.40 g^2 + 0.10 l), cut off from UAH) and DriveSafe's
cues alone.
Outputs data/ai_opt_generalize.csv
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
W = np.array([0.35, 0.15, 0.40, 0.10])
KAN, CUES = ["speed", "accel", "gap", "lane"], ["o15", "h05", "brake", "accel_ev"]
SETS = {"AI_opt": KAN + ["mem"] + CUES, "formula only": None, "DriveSafe cues only": CUES}


def kan(T):
    k = ~np.isnan(T)
    return 100 * (np.where(k, T, 0) * W).sum(-1) / np.maximum((k * W).sum(-1), 1e-9)


def prep(d):
    d = per_second_terms(d).sort_values(["vid", "t"])
    v = d["speed_kmh"] / 3.6
    thw = np.where(d["gap_m"] > 0, d["gap_m"] / v.clip(lower=0.5), np.inf)
    T = np.c_[(d["speed_kmh"] / 150).clip(upper=1) ** 2, (d["accel"].abs() / 5).clip(upper=1), d["t_prox2"], d["t_wave"]]
    lim = d["speed_limit_kmh"] if "speed_limit_kmh" in d else pd.Series(np.nan, index=d.index)
    o15 = (d["speed_kmh"] > 1.15 * lim).astype(float).where(lim > 0).to_numpy()
    return d, T, o15, (thw < 0.5).astype(float)


def feats_for(t, T, o15, h05, acc, start, end):
    m = (t > start) & (t <= end)
    past = t <= end
    wt = np.exp(-(end - t[past]) / 300.0)[:, None]
    X = T[past]
    k = ~np.isnan(X)
    n = (k * wt).sum(0)                          # a signal never seen stays unknown, it does not count as zero
    r = {"o15": np.nanmean(o15[m]) if np.isfinite(o15[m]).any() else 0.0, "h05": h05[m].mean(),
         "brake": float(np.sum(acc[m] < -0.19 * G)) * 60 / max(m.sum(), 1),
         "accel_ev": float(np.sum(acc[m] > 0.12 * G)) * 60 / max(m.sum(), 1),
         "mem": kan(np.where(n > 0, (np.where(k, X, 0) * wt).sum(0) / np.maximum(n, 1e-9), np.nan))}
    r.update(dict(zip(KAN, np.nanmean(T[m], axis=0))))
    r["formula"] = kan(np.nanmean(T[m], axis=0))
    return r


def table(d, windows):
    """windows: function(t array) -> list of (start, end, tag)"""
    d, T, o15, h05 = prep(d)
    rows = []
    vids = d["vid"].to_numpy()
    starts = np.flatnonzero(np.r_[True, vids[1:] != vids[:-1]])
    ends = np.r_[starts[1:], len(vids)]
    t_all, acc_all, lab = d["t"].to_numpy(), d["accel"].to_numpy(float), d["label"].to_numpy()
    for a, b in zip(starts, ends):
        t = t_all[a:b]
        for s, e, extra in windows(t, a, b):
            r = feats_for(t, T[a:b], o15[a:b], h05[a:b], acc_all[a:b], s, e)
            r.update({"vid": vids[a], "label": lab[a], **extra})
            rows.append(r)
    return pd.DataFrame(rows)


def sixty(t, a, b):
    return [(e - 60, e, {}) for e in np.arange(t[0] + 60, t[-1] + 1e-9, 30)]


def youden(s, y):
    c = np.unique(np.quantile(s, np.linspace(0.01, 0.99, 99)))
    return c[int(np.argmax([(s[y] > x).mean() + (s[~y] <= x).mean() for x in c]))]


def main():
    u = pd.read_csv(os.path.join(DATA_DIR, "clean", "uah.csv.gz"))
    u = u[u["label"].isin(["aggressive", "normal"])]
    tr = table(u, sixty)
    ytr = (tr["label"] == "aggressive").to_numpy()
    tests = {}
    for src, envs in (("planted", ("highway", "urban")), ("planted_de", ("autobahn",))):
        p = pd.read_csv(os.path.join(DATA_DIR, "clean", f"{src}.csv.gz"))
        p = p[p["group"].astype(int) >= 7]
        for env in envs:
            q = p[(p["environment"] == env) | (p["scenario"].astype(str).str.startswith(env))]
            q = q[q["label"].isin(["aggressive", "normal"])]
            if len(q):
                tests[f"SUMO {env} (true types)"] = table(q, sixty)
    h = pd.read_csv(os.path.join(DATA_DIR, "clean", "highd.csv.gz"))
    keep = pd.Series(h["vid"].unique()).sample(20000, random_state=0)
    h = h[h["vid"].isin(keep)].copy()
    v = h["speed_kmh"] / 3.6
    thw = np.where(h["gap_m"] > 0, h["gap_m"] / v.clip(lower=0.5), np.inf)
    h["broken"] = (thw < 0.9) | (h.get("speed_limit_kmh", pd.Series(np.nan, index=h.index)).pipe(
        lambda L: (h["speed_kmh"] >= 1.2 * L) & (L > 0)))
    h["label"] = h["vid"].map(h.sort_values("t").groupby("vid").apply(
        lambda g: "aggressive" if g["broken"].to_numpy()[len(g) // 2:].mean() >= 0.5 else "normal"))

    def first_half(t, a, b):
        return [(t[0] - 1, t[len(t) // 2 - 1], {})] if len(t) >= 10 else []
    tests["highD (real German, future rule break)"] = table(h, first_half)
    rows = []
    for name, cols in SETS.items():
        if cols is None:
            s_tr = tr["formula"].to_numpy()
            cut = youden(s_tr, ytr)
            score = {k: te["formula"].to_numpy() for k, te in tests.items()}
        else:
            Xtr = np.nan_to_num(tr[cols].to_numpy(float))
            s_tr = logistic(Xtr, ytr.astype(float), Xtr)
            cut = youden(s_tr, ytr)
            score = {k: logistic(Xtr, ytr.astype(float), np.nan_to_num(te[cols].to_numpy(float))) for k, te in tests.items()}
        for k, te in tests.items():
            y = (te["label"] == "aggressive").to_numpy()
            p = score[k] > cut
            rows.append({"model": name, "test": k, "items": len(te), "aggressive_share": y.mean(),
                         "AUC": auc(score[k], y), "balanced_accuracy": 0.5 * (p[y].mean() + (~p[~y]).mean())})
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(DATA_DIR, "ai_opt_generalize.csv"), index=False)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main()
