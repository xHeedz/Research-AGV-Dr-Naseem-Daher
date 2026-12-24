"""
Assumed values against real recordings.   python scripts/source_checks.py   -> data/source_checks.csv

1 lane width and offset of UAH, largest speed and acceleration
2 the simulated driver types against the 10th, 50th and 90th percentile of real cars on highD: following headway (median
  of the seconds below 3 s of a car) and free speed over the limit (no car within 4 s, cars above 95 km/h, no trucks)
3 the rule for recordings without labels on highD (later headway or speeding), every threshold varied
4 forms of the acceleration term on highD (same rule)
"""
import glob
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA_DIR  # noqa: E402
from drivesafe_compare import ROOT, auc  # noqa: E402
from model.final_index import closeness, index_score  # noqa: E402

CLEAN = os.path.join(DATA_DIR, "clean")
OUT = []


def add(check, item, value):
    OUT.append({"check": check, "item": item, "value": float(value)})


def lanes():
    L = [np.loadtxt(os.path.join(t, "PROC_LANE_DETECTION.txt")) for t in sorted(glob.glob(os.path.join(ROOT, "D*", "2015*")))]
    L = np.concatenate([x[x[:, 4] == 2] for x in L])
    add("UAH", "median lane width, m", np.median(L[:, 3]))
    add("UAH", "offset at which a car of 1.8 m touches the marking, m", (np.median(L[:, 3]) - 1.8) / 2)
    u = pd.read_csv(os.path.join(CLEAN, "uah.csv.gz"))
    add("UAH", "largest speed, km/h", u["speed_kmh"].max())
    for q in (0.99, 0.999):
        add("UAH", f"{q:.1%} percentile of |acceleration|, m/s2", u["accel"].abs().quantile(q))


def types(h):
    def headway(d):
        d = d[(d["speed_kmh"] > 20) & (d["gap_m"] > 0)]
        x = d["gap_m"] / (d["speed_kmh"] / 3.6)
        g = x[x < 3].groupby(d["vid"])
        return g.median()[g.size() >= 8]

    def free(d):
        x = np.where(d["gap_m"] > 0, d["gap_m"] / (d["speed_kmh"] / 3.6), np.inf)
        d = d[(x > 4) & (d["speed_limit_kmh"] > 0) & (d["speed_kmh"] > 40)]
        g = d.groupby("vid")
        return g["speed_kmh"].mean(), g["speed_limit_kmh"].first()
    p = pd.read_csv(os.path.join(CLEAN, "planted_fresh.csv.gz"),
                    usecols=["vid", "speed_kmh", "gap_m", "speed_limit_kmh", "scenario", "label"])
    lab = p.groupby("vid")["label"].first()
    real = headway(h)
    sim = headway(p[p["scenario"].isin(["highway_medium", "merge_medium", "jam_jam"])])
    v, lim = free(h)
    vs, ls = free(p[p["scenario"] == "highway_low"])
    r = (v / lim)[v > 95]
    for q, t in ((0.1, "aggressive"), (0.5, "normal"), (0.9, "conservative")):
        add("following headway, s", f"highD {q:.0%}", real.quantile(q))
        add("following headway, s", f"simulated {t}", sim[lab.reindex(sim.index) == t].median())
        add("free speed / limit", f"highD {1 - q:.0%}", r.quantile(1 - q))
        add("free speed / limit", f"simulated {t}", (vs / ls)[lab.reindex(vs.index) == t].median())


def rule(h):
    d = h[h["speed_kmh"] >= 5].sort_values(["vid", "t"])
    i, n = d.groupby("vid").cumcount(), d.groupby("vid")["t"].transform("size")
    d, i, n = d[n >= 10], i[n >= 10], n[n >= 10]
    first = (i < n // 2).to_numpy()
    v = d["speed_kmh"].to_numpy() / 3.6
    gap = np.where(d["gap_m"].isna(), np.nan, d["gap_m"].where(d["gap_m"] > 0, 1e9))
    over = (d["speed_kmh"] / d["speed_limit_kmh"].where(d["speed_limit_kmh"] > 0) - 1).to_numpy()
    T = pd.DataFrame({"v": np.minimum(v * 3.6 / 150, 1) ** 2, "a": np.minimum(d["accel"].abs().to_numpy() / 5, 1),
                      "g": closeness(gap, v, 0.5), "l": np.minimum(d["wave_m"].abs().to_numpy() / 1.5, 1)})
    vid = d["vid"].to_numpy()
    M = T[first].groupby(vid[first]).mean()
    s = index_score(M.to_numpy())
    for hw, ov, sh in ((0.9, 0.2, 0.5), (0.7, 0.2, 0.5), (1.0, 0.2, 0.5), (1.2, 0.2, 0.5), (0.9, 0.1, 0.5), (0.9, 0.3, 0.5),
                       (0.9, 0.2, 0.3), (0.9, 0.2, 0.7)):
        broken = pd.Series(((gap / v < hw) | (over >= ov))[~first]).groupby(vid[~first]).mean()
        y = (broken >= sh).reindex(M.index).to_numpy()
        add("AUC of the index, later rule break on highD", f"headway {hw} s, over {ov:.0%}, share {sh}", auc(s, y))
        if (hw, ov, sh) == (0.9, 0.2, 0.5):
            a = d["accel"].to_numpy()[first]
            for name, x in (("magnitude", np.abs(a)), ("squared", a ** 2), ("square root", np.sqrt(np.abs(a))),
                            ("speeding up only", np.maximum(a, 0)), ("braking only", np.maximum(-a, 0))):
                add("AUC of the acceleration term alone, highD", name, auc(pd.Series(x).groupby(vid[first]).mean().reindex(M.index), y))


def main():
    lanes()
    h = pd.read_csv(os.path.join(CLEAN, "highd.csv.gz"), usecols=["vid", "t", "speed_kmh", "accel", "gap_m", "wave_m", "speed_limit_kmh"])
    types(h)
    rule(h)
    out = pd.DataFrame(OUT)
    out.to_csv(os.path.join(DATA_DIR, "source_checks.csv"), index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main()
