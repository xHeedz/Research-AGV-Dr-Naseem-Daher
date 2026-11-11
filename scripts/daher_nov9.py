"""
Analyses for Dr. Daher's 9 Nov points: weights as a multi objective non convex problem, parameter sensitivity,
DriveSafe style thresholded terms inside the formula, and how the formula scores other countries' traffic.

    python scripts/daher_nov9.py

Data: data/clean/uah.csv.gz (aggressive vs normal, drivers D1 to D6) and data/clean/planted.csv.gz (SUMO planted
drivers, a fixed sample of 4,000 cars from fit seeds 0 to 6 and 3,000 from test seeds 7 to 9). 10 s windows, every
term = mean over the window (at least 8 s moving).
1. weights: every weight vector of the 0.05 grid (1,771); AUC on UAH, SUMO A vs N, SUMO N vs C; Pareto front of
   UAH against SUMO; grid local maxima of the mean criterion (a move of 0.05 between two weights is a neighbour).
2. sensitivity: each saturation constant (150 km/h, 5 m/s2, 50 m, 3 s, 1.5 m) and the aggressive cut off scaled
   0.5 to 1.5 with the reference weights fixed.
3. thresholds: share of seconds under 0.5 s headway (h05) and more than 15% over the limit (o15) as two extra terms;
   weights on a 0.1 grid (3,003), same criterion; UAH leave one driver out, SUMO test seeds.
4. other countries: reference score of every dataset's windows (data/clean/windows_*.csv.gz).
Outputs data/nov9_*.csv, data/nov9_summary.json
"""
import itertools
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA_DIR  # noqa: E402
from fit_reference_weights import auc_cols, scores_all  # noqa: E402
from model.aggressiveness_model import PROX_MIX, REF_CUTOFFS, REF_WEIGHTS, reference_score  # noqa: E402

CLEAN = os.path.join(DATA_DIR, "clean")
BASE = {"speed_max": 150.0, "accel_max": 5.0, "gap_max": 50.0, "thw_max": 3.0, "wave_max": 1.5}
COLS = ["vid", "group", "label", "environment", "t", "speed_kmh", "accel", "gap_m", "wave_m", "speed_limit_kmh"]


def load():
    u = pd.read_csv(os.path.join(CLEAN, "uah.csv.gz"), usecols=COLS)
    u = u[u["label"].isin(["normal", "aggressive"])]
    p = pd.read_csv(os.path.join(CLEAN, "planted.csv.gz"), usecols=COLS)
    rng = np.random.default_rng(0)
    vids = p.groupby("vid")["group"].first()
    fit = rng.choice(vids[vids <= 6].index, 4000, replace=False)
    test = rng.choice(vids[vids >= 7].index, 3000, replace=False)
    p = p[p["vid"].isin(np.r_[fit, test])]
    return u[u["speed_kmh"] >= 5].copy(), p[p["speed_kmh"] >= 5].copy()


def terms(d, P):
    v = d["speed_kmh"].to_numpy(float)
    a = d["accel"].to_numpy(float)
    gap = d["gap_m"].to_numpy(float)
    wave = d["wave_m"].to_numpy(float)
    lim = d["speed_limit_kmh"].to_numpy(float)
    alpha = d["environment"].map(PROX_MIX).fillna(0.5).to_numpy(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        metres = np.where((gap > 0) & (gap <= P["gap_max"]), 1 - gap / P["gap_max"], 0.0) ** 2
        thw = np.where((gap > 0) & (v / 3.6 >= 0.5), gap / np.maximum(v / 3.6, 0.5), 0.0)
        head = np.where((thw > 0) & (thw <= P["thw_max"]), 1 - thw / P["thw_max"], 0.0) ** 2
        h05 = np.where(np.isnan(gap), np.nan, ((thw > 0) & (thw < 0.5)).astype(float))
        o15 = np.where(lim > 0, (v > 1.15 * lim).astype(float), np.nan)
    return pd.DataFrame({"vid": d["vid"].to_numpy(), "block": (d["t"].to_numpy() // 10).astype(int),
                         "speed": np.minimum(v / P["speed_max"], 1),
                         "accel2": np.minimum(np.abs(a) / P["accel_max"], 1) ** 2,
                         "prox2": np.where(np.isnan(gap), np.nan, alpha * metres + (1 - alpha) * head),
                         "wave": np.where(np.isnan(wave), np.nan, np.minimum(np.abs(wave) / P["wave_max"], 1)),
                         "h05": h05, "o15": o15})


def windows(d, P):
    t = terms(d, P)
    g = t.groupby(["vid", "block"])
    w = g.mean()
    w = w[g.size() >= 8].reset_index()
    meta = d.groupby("vid")[["group", "label"]].first()
    return w.join(meta, on="vid")


def grid(n, k):
    return np.array([g for g in itertools.product(range(n + 1), repeat=k) if sum(g) == n], float) / n


def sets(u, p, cols):
    fit, test = p[p["group"].astype(int) <= 6], p[p["group"].astype(int) >= 7]
    out = {}
    for name, w in (("uah", u), ("fit", fit), ("test", test)):
        for pos, neg in (("aggressive", "normal"), ("normal", "conservative")):
            m = w["label"].isin([pos, neg]).to_numpy()
            if (w.loc[m, "label"] == neg).any():
                out[f"{name}_{pos[0].upper()}{neg[0].upper()}"] = (w.loc[m, cols].to_numpy(float),
                                                                    (w.loc[m, "label"] == pos).astype(int).to_numpy(),
                                                                    w.loc[m, "group"].to_numpy())
    return out


def aucs(S, G):
    return {k: auc_cols(scores_all(T, G), y) for k, (T, y, _) in S.items()}


def local_maxima(G, f, step):
    keys = {tuple(np.round(g / step).astype(int)): i for i, g in enumerate(G)}
    n = 0
    for i, g in enumerate(G):
        k = np.round(g / step).astype(int)
        best = True
        for a, b in itertools.permutations(range(len(k)), 2):
            if k[a] == 0:
                continue
            kk = k.copy()
            kk[a] -= 1
            kk[b] += 1
            j = keys.get(tuple(kk))
            if j is not None and f[j] > f[i]:
                best = False
                break
        n += best
    return n


def pareto(x, y):
    order = np.argsort(-x)
    front, best = [], -np.inf
    for i in order:
        if y[i] > best:
            front.append(i)
            best = y[i]
    return np.array(front)


def main():
    u, p = load()
    wu, wp = windows(u, BASE), windows(p, BASE)
    T4 = ["speed", "accel2", "prox2", "wave"]
    S = sets(wu, wp, T4)
    summary = {"windows_uah": len(wu), "windows_sumo": len(wp)}

    # 1. weights
    G = grid(20, 4)
    A = aucs(S, G)
    crit = np.nanmean([A["uah_AN"], A["fit_AN"], A["fit_NC"]], axis=0)
    sumo = (A["test_AN"] + A["test_NC"]) / 2
    df = pd.DataFrame(G, columns=[f"w_{c}" for c in T4]).assign(uah=A["uah_AN"], sumo_AN=A["test_AN"],
                                                                sumo_NC=A["test_NC"], sumo=sumo, criterion=crit)
    df["pareto"] = False
    df.loc[pareto(df["uah"].to_numpy(), df["sumo"].to_numpy()), "pareto"] = True
    ref = int(np.argmin(np.abs(G - np.array(REF_WEIGHTS)).sum(axis=1)))
    df["reference"] = False
    df.loc[ref, "reference"] = True
    df.to_csv(os.path.join(DATA_DIR, "nov9_weights.csv"), index=False)
    best_u, best_s = df.loc[df["uah"].idxmax()], df.loc[df["sumo"].idxmax()]
    summary["weights"] = {"local_maxima": int(local_maxima(G, crit, 0.05)), "n_candidates": len(G),
                          "reference": {k: round(float(df.loc[ref, k]), 3) for k in ("uah", "sumo_AN", "sumo_NC", "criterion")},
                          "best_uah": {"w": G[best_u.name].round(2).tolist(), "uah": round(best_u["uah"], 3),
                                       "sumo": round(best_u["sumo"], 3)},
                          "best_sumo": {"w": G[best_s.name].round(2).tolist(), "uah": round(best_s["uah"], 3),
                                        "sumo": round(best_s["sumo"], 3)},
                          "within_0.01_of_best_criterion": int((crit >= np.nanmax(crit) - 0.01).sum()),
                          "pareto_points": int(df["pareto"].sum())}

    # 2. sensitivity (reference weights fixed)
    rows = []
    W = np.array(REF_WEIGHTS)[None]
    for prm in list(BASE) + ["cutoff"]:
        for s in (0.5, 0.75, 1.0, 1.25, 1.5):
            P = dict(BASE)
            if prm != "cutoff":
                P[prm] = BASE[prm] * s
            a, b = (windows(u, P), windows(p, P)) if prm != "cutoff" else (wu, wp)
            SS = sets(a, b, T4)
            r = {"parameter": prm, "scale": s}
            for k in ("uah_AN", "test_AN", "test_NC"):
                T, y, _ = SS[k]
                sc = scores_all(T, W)[:, 0]
                r[k] = float(auc_cols(sc[:, None], y)[0])
                cut = REF_CUTOFFS[1] * (s if prm == "cutoff" else 1.0) if k != "test_NC" else REF_CUTOFFS[0]
                pred = sc >= cut
                r[k + "_balacc"] = float((pred[y == 1].mean() + (~pred[y == 0]).mean()) / 2)
            rows.append(r)
            print(r, flush=True)
    sens = pd.DataFrame(rows)
    sens.to_csv(os.path.join(DATA_DIR, "nov9_sensitivity.csv"), index=False)

    # 3. thresholded terms
    T6 = T4 + ["h05", "o15"]
    S6 = sets(wu, wp, T6)
    G6 = grid(10, 6)
    single = {c: {k: round(float(auc_cols(S6[k][0][:, [i]] * 100, S6[k][1])[0]), 3) for k in ("uah_AN", "test_AN")}
              for i, c in enumerate(T6)}
    out = {}
    for name, cols, Gr in (("reference terms", T4, G6[(G6[:, 4] == 0) & (G6[:, 5] == 0)][:, :4]),
                           ("+ DriveSafe thresholds", T6, G6)):
        SS = sets(wu, wp, cols)
        A6 = aucs(SS, Gr)
        best = Gr[int(np.nanargmax(np.nanmean([A6["uah_AN"], A6["fit_AN"], A6["fit_NC"]], axis=0)))]
        T, y, grp = SS["uah_AN"]
        lodo = []
        for drv in np.unique(grp):
            tr, te = grp != drv, grp == drv
            c = np.nanmean([auc_cols(scores_all(T[tr], Gr), y[tr]), A6["fit_AN"], A6["fit_NC"]], axis=0)
            lodo.append(float(auc_cols(scores_all(T[te], Gr[[int(np.nanargmax(c))]]), y[te])[0]))
        out[name] = {"weights": dict(zip(cols, best.round(2).tolist())), "uah_lodo": round(float(np.mean(lodo)), 3),
                     "sumo_AN": round(float(auc_cols(scores_all(SS["test_AN"][0], best[None]), SS["test_AN"][1])[0]), 3),
                     "sumo_NC": round(float(auc_cols(scores_all(SS["test_NC"][0], best[None]), SS["test_NC"][1])[0]), 3)}
        print(name, out[name], flush=True)
    summary["thresholds"] = {"single_term_auc": single, "formulas": out}

    # 4. other countries
    rows = []
    for name, f, lab in (("UAH Spain, normal", "uah", "normal"), ("UAH Spain, aggressive", "uah", "aggressive"),
                         ("SUMO normal", "planted", "normal"), ("SUMO aggressive", "planted", "aggressive"),
                         ("NGSIM US-101 (USA, jam)", "ngsim_us_101", None), ("NGSIM I-80 (USA)", "ngsim_i_80", None),
                         ("NGSIM Lankershim (USA, urban)", "ngsim_lankershim", None),
                         ("highD (Germany, autobahn)", "highd", None), ("exiD (Germany, ramps)", "exid", None),
                         ("rounD (Germany, roundabouts)", "round", None),
                         ("pNEUMA (Athens, dense urban)", "pneuma", None)):
        w = pd.read_csv(os.path.join(CLEAN, f"windows_{f}.csv.gz"),
                        usecols=["label", "t_speed", "t_accel2", "t_prox2", "t_wave", "speed_kmh"])
        if lab:
            w = w[w["label"] == lab]
        s = reference_score(w[["t_speed", "t_accel2", "t_prox2", "t_wave"]].to_numpy(float))
        rows.append({"dataset": name, "windows": len(w), "median_speed_kmh": float(w["speed_kmh"].median()),
                     "median_score": float(np.nanmedian(s)), "share_aggressive": float(np.nanmean(s >= REF_CUTOFFS[1])),
                     "p90_score": float(np.nanpercentile(s, 90))})
    c = pd.DataFrame(rows)
    c.to_csv(os.path.join(DATA_DIR, "nov9_countries.csv"), index=False)
    print(c.round(3).to_string(index=False))
    json.dump(summary, open(os.path.join(DATA_DIR, "nov9_summary.json"), "w"), indent=1, default=float)
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main()
