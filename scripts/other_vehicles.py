"""
Classifying the other vehicles from the ego's own sensors (Dr. Daher, 25 Nov).

    python scripts/other_vehicles.py            (then --fused: several egos pool their views)

The ego watches its six neighbours: the nearest car ahead and behind in its own lane, the left lane and the right
lane, within 60 m. It does not read their telemetry; it measures them like a radar would, with noise:
  range (sd 0.3 m), range rate (sd 0.2 m/s), lateral offset (sd 0.1 m), its own speed (sd 0.1 m/s).
From these it rebuilds each neighbour's speed (own speed + range rate), acceleration (change of that speed, 3 s mean),
lane wobble (lateral offset) and, where both cars are in view, its gap (car behind the ego: range to the ego; car
behind on a side lane: distance to the car ahead of it on that lane). Gaps it cannot see are left out.
Score per neighbour = the final formula AI = 100 (0.35 v^2 + 0.15 a + 0.40 g^2 + 0.10 l) averaged over the seconds
in view. Truth = the planted SUMO type of the neighbour, never seen by the ego ("god view" = the same formula on the
neighbour's own exact data over the same seconds, as the upper bound).
Cut off fitted on seed 0 (Youden), tested on seeds 1 and 2.
Outputs data/other_vehicles.csv (one row per ego / neighbour pair), data/other_vehicles_summary.csv
"""
import glob
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from paths import DATA_DIR  # noqa: E402
from model.aggressiveness_model import reference_terms  # noqa: E402

RNG = np.random.default_rng(0)
RANGE_M, CAR_LEN = 60.0, 5.0
SD = dict(rng=0.3, rr=0.2, lat=0.1, ego=0.1)
W = np.array([0.35, 0.15, 0.40, 0.10])
EGOS_PER_RUN = 200
SLOTS = ["front", "rear", "left front", "left rear", "right front", "right rear"]


def terms(v_ms, a, gap, lat, env):
    T = reference_terms(v_ms * 3.6, a, gap, lat, env)
    return np.c_[T[:, 0] ** 2, np.sqrt(T[:, 1]), T[:, 2], T[:, 3]]


def score(T):
    k = ~np.isnan(T)
    return 100 * (np.where(k, T, 0) * W).sum(1) / np.maximum((k * W).sum(1), 1e-9)


def neighbours(snap):
    """snap: one second, one edge. returns {(ego, slot): (nbr, behind_nbr_leader)}"""
    out = {}
    by_lane = {l: g.sort_values("pos_m") for l, g in snap.groupby("lane")}
    for l, g in by_lane.items():
        ids, pos = g["vid"].to_numpy(), g["pos_m"].to_numpy()
        for side, dl in (("", 0), ("left ", 1), ("right ", -1)):
            if l + dl not in by_lane:
                continue
            h = by_lane[l + dl]
            hid, hpos = h["vid"].to_numpy(), h["pos_m"].to_numpy()
            for e, p in zip(ids, pos):
                j = np.searchsorted(hpos, p, side="right")
                ahead = j if dl else j          # first car with pos > p (own lane: skips the ego itself)
                behind = (j - 1 if dl else j - 2)
                if ahead < len(hid) and hpos[ahead] - p <= RANGE_M:
                    out[(e, side + "front")] = (hid[ahead], None)
                if behind >= 0 and p - hpos[behind] <= RANGE_M:
                    lead = hid[ahead] if (dl and ahead < len(hid) and hpos[ahead] - p <= RANGE_M) else (e if not dl else None)
                    out[(e, side + "rear")] = (hid[behind], lead)
    return out


def run(path):
    d = pd.read_csv(path)
    scen = os.path.basename(path).split("_s")[0]
    env = "urban" if scen == "urban" else "highway"
    d = d[d["speed_ms"] * 3.6 >= 5]
    egos = set(pd.Series(d["vid"].unique()).sample(min(EGOS_PER_RUN, d["vid"].nunique()), random_state=1))
    idx = d.set_index(["t", "vid"])
    obs = []
    for (t, edge), snap in d.groupby(["t", "edge"]):
        for (e, slot), (n, lead) in neighbours(snap).items():
            if e in egos:
                obs.append((e, slot, n, t, lead))
    o = pd.DataFrame(obs, columns=["ego", "slot", "nbr", "t", "lead"])
    E = idx.loc[list(zip(o["t"], o["ego"]))].reset_index(drop=True)
    N = idx.loc[list(zip(o["t"], o["nbr"]))].reset_index(drop=True)
    has_lead = o["lead"].notna().to_numpy()
    L = idx.reindex(list(zip(o["t"], o["lead"].fillna("")))).reset_index(drop=True)
    n_obs = len(o)
    v_ego_m = E["speed_ms"].to_numpy() + RNG.normal(0, SD["ego"], n_obs)
    v_nb_m = v_ego_m + (N["speed_ms"] - E["speed_ms"]).to_numpy() + RNG.normal(0, SD["rr"], n_obs)
    lat_m = N["lat_m"].to_numpy() + RNG.normal(0, SD["lat"], n_obs)
    gap_m = np.where(has_lead, (L["pos_m"] - N["pos_m"]).to_numpy() - CAR_LEN + RNG.normal(0, SD["rng"], n_obs), np.nan)
    o = o.assign(v_m=v_nb_m, lat_m=lat_m, gap_m=gap_m, v_true=N["speed_ms"].to_numpy(), a_true=N["accel_ms2"].to_numpy(),
                 gap_true=N["gap_m"].to_numpy(), lat_true=N["lat_m"].to_numpy(), label=N["label"].to_numpy())
    rows = []
    for (e, n), g in o.sort_values("t").groupby(["ego", "nbr"]):
        if len(g) < 5:
            continue
        a_m = pd.Series(np.gradient(g["v_m"].to_numpy(), g["t"].to_numpy())).rolling(3, min_periods=1).mean().to_numpy()
        Te = terms(g["v_m"].to_numpy(), a_m, g["gap_m"].to_numpy(), g["lat_m"].to_numpy(), env)
        Tg = terms(g["v_true"].to_numpy(), g["a_true"].to_numpy(), g["gap_true"].to_numpy(), g["lat_true"].to_numpy(), env)
        rows.append({"scenario": scen, "seed": int(path.split("_s")[-1][0]), "ego": e, "nbr": n,
                     "slot": g["slot"].mode().iloc[0], "seconds": len(g), "label": g["label"].iloc[0],
                     "gap_seen": float(np.mean(~np.isnan(g["gap_m"]))),
                     "ego_view": float(np.nanmean(score(Te))), "god_view": float(np.nanmean(score(Tg)))})
    return pd.DataFrame(rows)


def auc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, bool)
    if y.all() or (~y).all():
        return np.nan
    r = pd.Series(s).rank().to_numpy()
    return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())


def youden(s, y):
    c = np.unique(np.quantile(s, np.linspace(0.01, 0.99, 99)))
    j = [(s[y] > x).mean() + (s[~y] <= x).mean() for x in c]
    return c[int(np.argmax(j))]


def main():
    df = pd.concat([run(p) for p in sorted(glob.glob(os.path.join(DATA_DIR, "sumo_neighbours", "*.csv.gz")))])
    df.to_csv(os.path.join(DATA_DIR, "other_vehicles.csv"), index=False)
    out = []
    for scen, g in df.groupby("scenario"):
        for view in ("ego_view", "god_view"):
            an = g[g["label"].isin(["aggressive", "normal"])]
            nc = g[g["label"].isin(["normal", "conservative"])]
            y = (g["label"] == "aggressive").to_numpy()
            fit, te = g["seed"] == 0, g["seed"] > 0
            if te.sum() == 0:
                fit = te = np.ones(len(g), bool)
            cut = youden(g.loc[fit, view].to_numpy(), y[fit])
            p, yt = g.loc[te, view].to_numpy() > cut, y[te]
            out.append({"scenario": scen, "view": view, "pairs": len(g),
                        "AUC_aggr_vs_normal": auc(an[view], an["label"] == "aggressive"),
                        "AUC_normal_vs_cons": auc(nc[view], nc["label"] == "normal"),
                        "balanced_acc_aggr_vs_rest": 0.5 * (p[yt].mean() + (~p[~yt]).mean()), "cutoff": cut})
    for (scen, slot), g in df.groupby(["scenario", "slot"]):
        an = g[g["label"].isin(["aggressive", "normal"])]
        out.append({"scenario": scen, "view": f"ego_view, {slot}", "pairs": len(g),
                    "AUC_aggr_vs_normal": auc(an["ego_view"], an["label"] == "aggressive")})
    bins = [5, 10, 20, 40, 1e9]
    df["obs_bin"] = pd.cut(df["seconds"], bins, right=False, labels=["5-10 s", "10-20 s", "20-40 s", "40+ s"])
    for b, g in df.groupby("obs_bin"):
        an = g[g["label"].isin(["aggressive", "normal"])]
        out.append({"scenario": "all", "view": f"ego_view, watched {b}", "pairs": len(g),
                    "AUC_aggr_vs_normal": auc(an["ego_view"], an["label"] == "aggressive")})
    out = pd.DataFrame(out)
    out.to_csv(os.path.join(DATA_DIR, "other_vehicles_summary.csv"), index=False)
    pd.set_option("display.width", 200)
    print(out.round(3).to_string(index=False))




def fused():
    """several egos watching the same car pool their views (seconds weighted); also only cars whose gap was seen"""
    df = pd.read_csv(os.path.join(DATA_DIR, "other_vehicles.csv"))
    rows = []
    for scen, g in df.groupby("scenario"):
        f = g.groupby(["seed", "nbr"]).apply(lambda x: pd.Series({
            "ego_view": np.average(x["ego_view"], weights=x["seconds"]), "label": x["label"].iloc[0],
            "egos": len(x), "seconds": x["seconds"].sum()})).reset_index()
        for name, h in (("single ego", g), ("fused over egos", f), ("fused, seen by >= 3 egos", f[f["egos"] >= 3])):
            an = h[h["label"].isin(["aggressive", "normal"])]
            rows.append({"scenario": scen, "view": name, "cars": len(h),
                         "AUC_aggr_vs_normal": auc(an["ego_view"], an["label"] == "aggressive")})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(DATA_DIR, "other_vehicles_fused.csv"), index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    fused() if "--fused" in sys.argv else main()
