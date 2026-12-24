"""
The index against human judgement on real American cars (NGSIM I-80).

    python scripts/human_ratings_i80.py

Cheung, Bera, Kubin, Gray and Manocha (IROS 2018, arXiv:1803.00881) showed 100 people rendered videos of NGSIM I-80
cars and asked how aggressive each driver was (7 point scale). They published the linear map from five trajectory
features to the rating, each feature scaled linearly between its 5th and 95th percentile:
    aggressive = 1.63 s_center + 4.04 v_nei - 0.46 s_front - 0.82 v_avg + 0.88 j_l - 2.58
    v_nei      sum over the other cars of max(0, (v - v_n) / distance), averaged over time
    s_center   lane drift: |offset| (mu + movement inside the lane during the last tau seconds), 0 within k seconds of
               a lane change
    s_front    distance to the car ahead,  v_avg  mean speed,  j_l  jerk across the lane
Mean error of the published map: 0.78 points of 7. The paper gives no values for mu, tau and k, so several are tried.
The ratings themselves are not published, so this is the average judgement of the raters as a formula, not a label per
car. Outputs data/human_ratings_i80.csv (one row per car) and data/human_ratings_i80_agreement.csv
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA_DIR  # noqa: E402
from datasets.ngsim import per_second, read_raw, trajectories  # noqa: E402
from drivesafe_compare import auc  # noqa: E402
from transfer_three_countries import per_car  # noqa: E402

RAW = os.path.abspath(os.path.join(DATA_DIR, "..", "..", "28:9:2026", "ngsim_i-80.csv"))
CACHE = os.path.join(DATA_DIR, "clean", "i80_positions.csv.gz")
B0 = dict(s_center=1.63, v_nei=4.04, s_front=-0.46, v_avg=-0.82, j_l=0.88, one=-2.58)


def positions():
    if not os.path.exists(CACHE):
        t = trajectories(read_raw(RAW, "i-80"))
        s = per_second(t)
        lat = t.assign(sec=t["t"].round()).groupby(["vehicle_id", "sec"])["x_lat"].mean()
        s["x"] = lat.reindex(pd.MultiIndex.from_arrays([s["vehicle_id"], s["t"]])).to_numpy()
        s.to_csv(CACHE, index=False)
    return pd.read_csv(CACHE).sort_values(["vehicle_id", "t"]).reset_index(drop=True)


def neighbours(s):
    out = np.zeros(len(s))
    period = (s["vehicle_id"] // 100000).to_numpy()
    for _, ix in s.groupby([period, "t"]).indices.items():
        v, y, x = s["speed_kmh"].to_numpy()[ix] / 3.6, s["pos"].to_numpy()[ix], s["x"].to_numpy()[ix]
        dist = np.hypot(y[:, None] - y, x[:, None] - x)
        np.fill_diagonal(dist, np.inf)
        out[ix] = (np.maximum(v[:, None] - v, 0) / np.maximum(dist, 1.0)).sum(1)
    return out


def drift(off, lane, mu, tau, k):
    change = np.flatnonzero(np.diff(lane) != 0) + 1
    near = np.zeros(len(off), bool)
    for c in change:
        near[max(0, c - k):c + k + 1] = True
    s = np.where(near, 0.0, off)
    move = np.r_[0.0, np.abs(np.diff(s))]
    return (np.abs(s) * (mu + pd.Series(move).rolling(tau, min_periods=1).sum().to_numpy())).mean()


def scale(x):
    lo, hi = np.nanpercentile(x, [5, 95])
    return (x - lo) / (hi - lo)


def agreement(f, s):
    """index and single terms against the rating (above neutral or not), first recording period, all lanes and without
    lane 1 (carpool lane: fast, with large gaps)"""
    d = pd.read_csv(os.path.join(DATA_DIR, "clean", "ngsim_i_80.csv.gz"))
    d = d.assign(vid=100000 + d["vid"].astype(int), label="normal", lane=np.nan)
    v = d[d["speed_kmh"] >= 5]
    q = per_car(d, T=120, min_s=20)
    a = v["accel"].groupby(v["vid"])
    q = q.assign(square=(v["accel"] ** 2).groupby(v["vid"]).mean(), up=a.apply(lambda x: x.clip(lower=0).mean()),
                 down=a.apply(lambda x: (-x).clip(lower=0).mean()))
    j = q.join(f["human"], how="inner")
    lane = s.groupby("vehicle_id")["lane"].median().reindex(j.index).round()
    rows = []
    for name, c in (("index", "score"), ("speed term", "tv"), ("acceleration, magnitude", "ta"), ("acceleration, squared", "square"),
                    ("speeding up only", "up"), ("braking only", "down"), ("closeness term", "tg"), ("lane term", "tl"),
                    ("speed above the traffic", "rel_p")):
        x, e = j[c].fillna(j[c].median()), lane >= 2
        rows.append({"score": name, "cars": len(j), "auc": auc(x, (j["human"] > 0).to_numpy()),
                     "auc_without_lane_1": auc(x[e], (j["human"][e] >= j["human"][e].quantile(0.88)).to_numpy())})
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(DATA_DIR, "human_ratings_i80_agreement.csv"), index=False)
    print(r.round(3).to_string(index=False))


def main():
    s = positions()
    s["nei"] = neighbours(s)
    centre = s.groupby("lane")["x"].transform("median")
    s["off"] = s["x"] - centre
    keep = s.groupby("vehicle_id")["t"].transform("size") >= 20
    rows = []
    for vid, g in s[keep].groupby("vehicle_id"):
        x = g["x"].to_numpy()
        gap = g["gap_m"].where(g["gap_m"] > 0)
        rows.append({"vid": vid, "v_nei": g["nei"].mean(), "s_front": gap.mean(), "v_avg": g["speed_kmh"].mean() / 3.6,
                     "j_l": np.abs(np.diff(x, 3)).mean(), "seconds": len(g), "lane_changes": int((np.diff(g["lane"]) != 0).sum()),
                     **{f"s_center|{mu}|{tau}|{k}": drift(g["off"].to_numpy(), g["lane"].to_numpy(), mu, tau, k)
                        for mu in (0.0, 0.5, 1.0) for tau in (3, 5, 10) for k in (2, 4)}})
    f = pd.DataFrame(rows).set_index("vid")
    f["s_front"] = f["s_front"].fillna(f["s_front"].quantile(0.95))
    ratings = {}
    for c in [c for c in f if c.startswith("s_center")]:
        ratings[c] = (B0["s_center"] * scale(f[c]) + sum(B0[k] * scale(f[k]) for k in ("v_nei", "s_front", "v_avg", "j_l"))
                      + B0["one"])
    R = pd.DataFrame(ratings)
    print("rank agreement between the settings of the lane drift the paper leaves open: lowest",
          round(R.corr("spearman").to_numpy().min(), 3))
    f["human"] = R["s_center|0.5|5|2"]
    f.to_csv(os.path.join(DATA_DIR, "human_ratings_i80.csv"))
    agreement(f, s)
    print(f["human"].describe().round(2).to_dict(), "share rated above neutral:", round((f["human"] > 0).mean(), 3))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main()
