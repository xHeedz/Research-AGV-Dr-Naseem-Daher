"""
Which shape for each term? Every combination of speed power (1, 2, 3, 4), acceleration power (0.5, 1, 2), gap
power (1, 2) and lane power (0.5, 1, 2), all changed together, weights refitted for each, tested on three sets (Dr. Daher, 25 Nov: convince ourselves why v^3).

    python scripts/shape_combos.py

Per second terms (each 0 to 1): v = speed / 150, a = |accel| / 5, c = closeness to the car ahead (square root of the
reference gap term, so c^2 is the reference), l = lane offset / 1.5. A combination (p, q, r) uses v^p, a^q, c^r, l,
each averaged over a 10 s window (powers taken per second, then averaged).
Weights: 0.05 grid (1,771 sets), criterion = mean AUC of UAH aggressive vs normal, SUMO aggressive vs normal and
SUMO normal vs conservative (SUMO fit seeds), as for the reference weights.
Tests: UAH with each driver held out (weights refitted without that driver), SUMO test seeds 7 to 9, and highD
(real German, no labels: first half of a track predicts a broken rule in the second half, headway < 0.9 s or 20%
over the limit), with the weights from the fit.
Outputs data/shape_combos.csv
"""
import itertools
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA_DIR  # noqa: E402
from daher_nov9 import load  # noqa: E402
from datasets.signals import add_signals  # noqa: E402
from datasets.windows import per_second_terms  # noqa: E402
from fit_reference_weights import auc_cols, scores_all  # noqa: E402

SPEED, ACCEL, GAP, LANE = (1, 2, 3, 4), (0.5, 1, 2), (1, 2), (0.5, 1, 2)
GRID = np.array([g for g in itertools.product(range(21), repeat=4) if sum(g) == 20], float) / 20


def base(d):
    """per second base terms v, a, c, l (NaN = unknown)"""
    d = per_second_terms(d)
    out = pd.DataFrame({"vid": d["vid"].to_numpy(), "t": d["t"].to_numpy(),
                        "v": np.minimum(d["speed_kmh"].to_numpy(float) / 150, 1),
                        "a": np.minimum(np.abs(d["accel"].to_numpy(float)) / 5, 1),
                        "c": np.sqrt(d["t_prox2"].to_numpy(float)), "l": d["t_wave"].to_numpy(float)})
    for p in SPEED:
        out[f"v{p}"] = out["v"] ** p
    for q in ACCEL:
        out[f"a{q}"] = out["a"] ** q
    for r in GAP:
        out[f"c{r}"] = out["c"] ** r
    for k in LANE:
        out[f"l{k}"] = out["l"] ** k
    return out


COLS = [f"v{p}" for p in SPEED] + [f"a{q}" for q in ACCEL] + [f"c{r}" for r in GAP] + [f"l{k}" for k in LANE]


def windows(d):
    b = base(d)
    b["block"] = (b["t"] // 10).astype(int)
    g = b.groupby(["vid", "block"])
    w = g[COLS].mean()[g.size() >= 8].reset_index()
    meta = d.groupby("vid")[["group", "label"]].first()
    return w.join(meta, on="vid")


def highd_tracks(n=20000):
    d = pd.read_csv(os.path.join(DATA_DIR, "clean", "highd.csv.gz"))
    keep = pd.Series(d["vid"].unique()).sample(n, random_state=0)
    d = add_signals(per_second_terms(d[d["vid"].isin(keep)]))
    b = base(d.drop(columns=[c for c in ("t_speed", "t_accel2", "t_prox2", "t_wave") if c in d]))
    v = d["speed_kmh"].to_numpy(float) / 3.6
    thw = np.where(d["gap_m"] > 0, d["gap_m"] / np.maximum(v, 0.5), np.inf)
    b["broken"] = (thw < 0.9) | (d["rel_limit"].fillna(-1).to_numpy() >= 0.2)
    b = b.sort_values(["vid", "t"])
    b["i"] = b.groupby("vid").cumcount()
    b["n"] = b.groupby("vid")["t"].transform("size")
    b = b[b["n"] >= 10]
    first, second = b[b["i"] < b["n"] // 2], b[b["i"] >= b["n"] // 2]
    f = first.groupby("vid")[COLS].mean()
    f["y"] = (second.groupby("vid")["broken"].mean() >= 0.5).astype(int)
    return f


def pairs(w, pos, neg, cols):
    m = w["label"].isin([pos, neg]).to_numpy()
    return w.loc[m, cols].to_numpy(float), (w.loc[m, "label"] == pos).astype(int).to_numpy(), w.loc[m, "group"].to_numpy()


def main():
    u, p = load()
    wu, wp = windows(u), windows(p)
    fit, test = wp[wp["group"].astype(int) <= 6], wp[wp["group"].astype(int) >= 7]
    hd = highd_tracks()
    print(f"UAH {len(wu)} windows, SUMO {len(wp)}, highD {len(hd)} tracks ({hd['y'].mean():.1%} rule breakers)", flush=True)
    rows = []
    for sp, ac, gp, ln in itertools.product(SPEED, ACCEL, GAP, LANE):
        cols = [f"v{sp}", f"a{ac}", f"c{gp}", f"l{ln}"]
        Tu, yu, gu = pairs(wu, "aggressive", "normal", cols)
        Ta, ya, _ = pairs(fit, "aggressive", "normal", cols)
        Tn, yn, _ = pairs(fit, "normal", "conservative", cols)
        sim = np.nanmean([auc_cols(scores_all(Ta, GRID), ya), auc_cols(scores_all(Tn, GRID), yn)], axis=0)
        crit = (np.nan_to_num(auc_cols(scores_all(Tu, GRID), yu)) + 2 * sim) / 3
        w = GRID[int(np.nanargmax(crit))]
        lodo = []
        for drv in np.unique(gu):
            tr, te = gu != drv, gu == drv
            c = (np.nan_to_num(auc_cols(scores_all(Tu[tr], GRID), yu[tr])) + 2 * sim) / 3
            lodo.append(float(auc_cols(scores_all(Tu[te], GRID[[int(np.nanargmax(c))]]), yu[te])[0]))
        Ts, ys, _ = pairs(test, "aggressive", "normal", cols)
        Tc, yc, _ = pairs(test, "normal", "conservative", cols)
        r = {"speed": f"v^{sp}", "accel": f"a^{ac}", "gap": f"c^{gp}", "lane": f"l^{ln}", "weights": " / ".join(f"{x:.2f}" for x in w),
             "uah_lodo": float(np.mean(lodo)),
             "sumo_AN": float(auc_cols(scores_all(Ts, w[None]), ys)[0]),
             "sumo_NC": float(auc_cols(scores_all(Tc, w[None]), yc)[0]),
             "highD_rule": float(auc_cols(scores_all(hd[cols].to_numpy(float), w[None]), hd["y"].to_numpy())[0])}
        r["mean_of_tests"] = np.mean([r["uah_lodo"], r["sumo_AN"], r["sumo_NC"], r["highD_rule"]])
        rows.append(r)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    out = pd.DataFrame(rows).sort_values("mean_of_tests", ascending=False)
    out.to_csv(os.path.join(DATA_DIR, "shape_combos.csv"), index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main()
