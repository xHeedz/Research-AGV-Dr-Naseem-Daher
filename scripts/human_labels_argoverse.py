"""
Can the index be tested on the drivers that people labelled in GraphRQI?  No: the published positions are not usable.

    python scripts/human_labels_argoverse.py

Chandra et al., GraphRQI, ICRA 2020: annotators gave 254 road users of two Argoverse recordings (Pittsburgh and Miami,
positions in metres, 10 Hz, 15.7 s) one of six labels. Aggressive: threatening, reckless, impatient (codes 0, 1, 2).
Conservative: careful, timid, cautious (3, 4, 5), as in the paper. Files: github.com/rohanchandra30/GraphRQI, data/argo,
kept outside the repository (no licence stated). They are Python pickles, so they are read by a loader that accepts
arrays only.
6% of the frames are missing: breaks up to 1 s are filled, longer ones split the track, pieces under 2 s are dropped.
Nothing is fitted here: the index is used as it is. There is no map, so no speed limit and no lane centre. Lane term: distance
to the car's own path smoothed over 3 s. Car ahead: nearest car within 1.8 m of the line of travel, 60 m, same direction.
Result: two cars overlap in most frames and about two thirds of the cars share one velocity, that of the recording car
(parked cars "drive"). Speed over ground and the gap to the car ahead cannot be computed, so the AUC values say nothing
about the index or about the labels: no signal separates the classes. The eight TRAF files of the same repository hold
boxes in pixels, without a scale.
Outputs data/human_labels_argoverse_check.csv, data/human_labels_argoverse.csv (AUC of the index and of single signals), data/human_labels_argoverse_cars.csv
"""
import io
import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from numpy.lib import format as npf

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA_DIR  # noqa: E402
from drivesafe_compare import auc  # noqa: E402
from model.final_index import closeness, index_score  # noqa: E402

RAW = os.path.abspath(os.path.join(DATA_DIR, "..", "..", "24-12-2026", "GraphRQI labels", "argo"))
SAFE = {("numpy.core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "scalar")}
MISSING = 10                      # frames (1 s): shorter breaks in a track are filled in a straight line, longer ones split it
LENGTH = 4.5                      # car length in m: positions are centres, the gap is between bumpers


class ArraysOnly(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in SAFE:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked {module}.{name}")


def read(name):
    with open(os.path.join(RAW, name), "rb") as f:
        npf._read_array_header(f, npf.read_magic(f))
        return ArraysOnly(io.BytesIO(f.read()), encoding="latin1").load()


def smooth(x, k):
    return pd.Series(x).rolling(k, center=True, min_periods=1).mean().to_numpy()


def tracks():
    data, labels = read("argo_data.npy"), read("argo_labels.npy")
    rows = [(v, f, int(o[0]), float(o[1][0]), float(o[1][1])) for v in range(2) for f in range(data.shape[1]) for o in data[v, f]]
    d = pd.DataFrame(rows, columns=["rec", "f", "id", "x", "y"]).sort_values(["rec", "id", "f"]).reset_index(drop=True)
    lab = {(v, int(i)): int(c) for v in range(2) for i, c in labels[v]}
    d["piece"] = (d.groupby(["rec", "id"])["f"].diff() > MISSING).cumsum()
    parts = []
    for (r, i, _), g in d.groupby(["rec", "id", "piece"]):
        if g["f"].iloc[-1] - g["f"].iloc[0] < 20:
            continue
        f = np.arange(g["f"].iloc[0], g["f"].iloc[-1] + 1)
        g = pd.DataFrame({"rec": r, "f": f, "id": i, "x": np.interp(f, g["f"], g["x"]), "y": np.interp(f, g["f"], g["y"])})
        x, y = smooth(g["x"], 9), smooth(g["y"], 9)
        vx, vy = np.gradient(x, 0.1), np.gradient(y, 0.1)
        v = smooth(np.hypot(vx, vy), 5)
        px, py = smooth(g["x"], 31), smooth(g["y"], 31)
        h = np.arctan2(np.gradient(py, 0.1), np.gradient(px, 0.1))
        off = -(x - px) * np.sin(h) + (y - py) * np.cos(h)
        a = np.gradient(smooth(v, 10), 0.1)
        turn = np.gradient(np.unwrap(np.arctan2(vy, vx)), 0.1)
        parts.append(g.assign(v=v, a=a, h=h, off=off, jerk=np.abs(np.gradient(smooth(a, 5), 0.1)),
                              side=np.minimum(np.abs(smooth(turn, 9) * v), 6)))
    d = pd.concat(parts, ignore_index=True)
    d["c"] = [lab[(r, i)] for r, i in zip(d["rec"], d["id"])]
    gap, rel, nei = np.zeros(len(d)), np.full(len(d), np.nan), np.zeros(len(d))
    for _, ix in d.groupby(["rec", "f"]).indices.items():
        x, y, h, v = (d[k].to_numpy()[ix] for k in ("x", "y", "h", "v"))
        dx, dy = x[None] - x[:, None], y[None] - y[:, None]
        ahead = dx * np.cos(h)[:, None] + dy * np.sin(h)[:, None]
        side = -dx * np.sin(h)[:, None] + dy * np.cos(h)[:, None]
        same = np.cos(h[None] - h[:, None]) > 0.7
        dist = np.hypot(dx, dy)
        np.fill_diagonal(dist, np.inf)
        ok = (ahead > 0) & (ahead < 60) & (np.abs(side) < 1.8) & same
        z = np.where(ok, ahead, np.inf).min(1)
        gap[ix] = np.where(np.isfinite(z), np.maximum(z - LENGTH, 0.5), 1e9)
        near = (dist < 60) & same
        n = near.sum(1)
        rel[ix] = np.where(n > 0, v - (near * v[None]).sum(1) / np.maximum(n, 1), np.nan)
        nei[ix] = (np.maximum(v[:, None] - v[None], 0) / np.maximum(dist, 1) * same).sum(1)
    return d.assign(gap=gap, rel=rel, nei=nei)


def check(d):
    """share of cars whose centre is under 2 m from another car's centre, and share moving with the common velocity"""
    rows = []
    for r, g in d.groupby("rec"):
        near, common, n = 0, 0, 0
        for _, k in g.groupby("f"):
            x, y, vx, vy = k["x"].to_numpy(), k["y"].to_numpy(), (k["v"] * np.cos(k["h"])).to_numpy(), (k["v"] * np.sin(k["h"])).to_numpy()
            dist = np.hypot(x[:, None] - x, y[:, None] - y)
            np.fill_diagonal(dist, np.inf)
            near += (dist.min(1) < 2).sum()
            common += (np.hypot(vx - np.median(vx), vy - np.median(vy)) < 1).sum()
            n += len(k)
        rows.append({"recording": r, "cars": g["id"].nunique(), "cars_per_frame": n / g["f"].nunique(),
                     "overlapping": near / n, "common_velocity": common / n})
    return pd.DataFrame(rows)


def cars(d, seconds=None):
    """one row per car over its first `seconds` seconds, moving frames only (5 km/h, as everywhere)"""
    rows = []
    for (r, i), g in d.groupby(["rec", "id"]):
        g = g if seconds is None else g.iloc[:int(seconds * 10)]
        g = g[g["v"] * 3.6 >= 5]
        if len(g) < 10:
            continue
        v, a, thw = g["v"].to_numpy(), g["a"].to_numpy(), (g["gap"] / g["v"]).to_numpy()
        T = np.c_[np.minimum(v * 3.6 / 150, 1) ** 2, np.minimum(np.abs(a) / 5, 1), closeness(g["gap"], v, 0.5),
                  np.minimum(np.abs(g["off"]) / 1.5, 1)].mean(0)
        rows.append({"rec": r, "id": i, "code": int(g["c"].iloc[0]), "aggressive": bool(g["c"].iloc[0] <= 2), "seconds": len(g) / 10,
                     "index": float(index_score(T)), "speed term": T[0], "acceleration term": T[1], "gap term": T[2],
                     "lane term": T[3], "squared acceleration": (a ** 2).mean(), "signed acceleration": a.mean(),
                     "jerk": g["jerk"].mean(), "sideways acceleration": g["side"].mean(),
                     "speed above the traffic": g["rel"].mean(), "speed past the neighbours": g["nei"].mean(),
                     "time under 0.9 s headway": (thw < 0.9).mean()})
    return pd.DataFrame(rows)


def main():
    d = tracks()
    k = check(d)
    k.to_csv(os.path.join(DATA_DIR, "human_labels_argoverse_check.csv"), index=False)
    print(k.round(3).to_string(index=False))
    q = cars(d)
    q.to_csv(os.path.join(DATA_DIR, "human_labels_argoverse_cars.csv"), index=False)
    print(len(q), "cars,", int(q["aggressive"].sum()), "aggressive;", pd.crosstab(q["rec"], q["code"]).to_string())
    print(q.groupby("aggressive").median(numeric_only=True).round(3).T.to_string())
    rng, rows = np.random.default_rng(0), []
    for c in q.columns[5:]:
        z = q[[c, "aggressive"]].dropna()
        x, y = z[c].to_numpy(), z["aggressive"].to_numpy()
        P, N = np.flatnonzero(y), np.flatnonzero(~y)
        b = [auc(np.r_[x[i], x[j]], np.r_[np.ones(len(i), bool), np.zeros(len(j), bool)])
             for i, j in ((rng.choice(P, len(P)), rng.choice(N, len(N))) for _ in range(1000))]
        rows.append({"signal": c, "seconds": "all", "cars": len(z), "auc": auc(x, y), "low": np.percentile(b, 2.5), "high": np.percentile(b, 97.5)})
    for s in (3, 5, 10, 15):
        k = cars(d, s)
        rows.append({"signal": "index", "seconds": s, "cars": len(k), "auc": auc(k["index"].to_numpy(), k["aggressive"].to_numpy())})
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(DATA_DIR, "human_labels_argoverse.csv"), index=False)
    print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main()
