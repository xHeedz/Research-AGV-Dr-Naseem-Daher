"""
Does the decision when to stop add anything? The agent of scripts/ppo_ai_opt.py against two rules without learning, both
reading the same AI_opt(n) on the same unseen UAH drivers and matched to the agent in mean watching time (no labels used).

    python scripts/agent_comparison.py   -> data/agent_comparison.csv

fixed    label every driver after the same number of seconds, the mean of the agent
limit    label as soon as |log odds| passes a limit, checked every second; the limit gives the same mean time
before   the agent of November, corrected (scripts/ppo_after.py)
Intervals of the difference in balanced accuracy: whole trips resampled 2,000 times, all seeds of a trip together.
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ppo_ai_opt as pa  # noqa: E402
from paths import DATA_DIR  # noqa: E402
from ppo_belief_summary import bal  # noqa: E402


def main():
    trips = pa.pb.load(extra=True)
    P, meta = [], []                                             # log odds of every start after 1, 2, ... 180 s
    for d in sorted({s["driver"] for s in trips}):
        m = pa.AIOpt([s for s in trips if s["driver"] != d])
        for s in (s for s in trips if s["driver"] == d):
            for a in range(0, s["T"] - 30 + 1, 60):
                b = np.array([m(pa.seen(s, a, n), n) for n in range(1, min(180, s["T"] - a) + 1)])
                P.append(np.r_[b, np.full(180 - len(b), np.nan)])
                meta.append((s["trip"], a, s["y"], len(b)))
    P, meta = np.array(P), pd.DataFrame(meta, columns=["trip", "start", "y", "n"])

    def rule(stop):
        k = np.minimum(stop, meta["n"].to_numpy())
        return meta.assign(seconds=k, label=P[np.arange(len(P)), k - 1] > 0)

    def limit(theta, H):
        over = np.abs(np.nan_to_num(P[:, :H])) >= theta
        return rule(np.where(over.any(1), over.argmax(1) + 1, H))

    y = meta.drop_duplicates("trip").set_index("trip")["y"]
    rng = np.random.default_rng(0)
    draws = [np.concatenate([rng.choice(t, len(t)) for t in (y.index[y], y.index[~y])]) for _ in range(2000)]
    count = pd.DataFrame({i: pd.Series(d).value_counts() for i, d in enumerate(draws)}).fillna(0)

    def boot(x):
        t, p, w = x["y"].to_numpy(bool), x["label"].to_numpy(bool), count.reindex(x["trip"]).fillna(0).to_numpy()
        return np.array([bal(t, p, w[:, i]) for i in range(w.shape[1])])

    e = pd.read_csv(os.path.join(DATA_DIR, "ppo_ai_opt_episodes.csv"))
    o = pd.read_csv(os.path.join(DATA_DIR, "ppo_after_watched_mem_cars.csv"))
    o = o[o["test"] == "UAH"]
    o = pd.DataFrame({"trip": o["car"].str.split("@").str[0], "y": o["true"] == "aggressive", "label": o["ppo"] == "aggressive",
                      "seconds": o["seconds"]})
    rows = []
    for (H, c), g in e.groupby(["H", "cost"]):
        T = g["seconds"].mean()
        grid = np.linspace(0.05, 6, 400)
        times = np.array([limit(t, H)["seconds"].mean() for t in grid])
        theta = grid[np.abs(times - T).argmin()]
        others = {"fixed": rule(np.full(len(P), int(round(T)))), "limit": limit(theta, H), "before": o}
        A, base = boot(g), bal(g["y"].to_numpy(bool), g["label"].to_numpy(bool))
        for k, x in others.items():
            v, d = bal(x["y"].to_numpy(bool), x["label"].to_numpy(bool)), A - boot(x)
            rows.append({"deadline": H, "cost": c, "agent": base, "agent_seconds": T, "against": k, "other": v,
                         "other_seconds": x["seconds"].mean(),
                         "limit_p": 1 / (1 + np.exp(-theta)) if k == "limit" else np.nan, "gain": base - v, "low": np.percentile(d, 2.5), "high": np.percentile(d, 97.5)})
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(DATA_DIR, "agent_comparison.csv"), index=False)
    print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main()
