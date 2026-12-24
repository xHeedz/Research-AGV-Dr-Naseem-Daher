"""
What the agent of scripts/ppo_belief.py is worth, without choosing its waiting cost on the test drivers.

    python scripts/ppo_belief_summary.py   -> data/ppo_belief_summary.csv

The cost of a second is chosen for each driver from the results on the other five, then read off for that driver.
Intervals: whole trips resampled 2,000 times, all seeds of a trip together. Old agent: scripts/ppo_after.py, seed 0.
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from paths import DATA_DIR  # noqa: E402


def bal(y, p, w=None):
    w = np.ones(len(y)) if w is None else w
    return 0.5 * (np.average(p[y], weights=w[y]) + np.average(~p[~y], weights=w[~y]))


def main():
    e = pd.read_csv(os.path.join(DATA_DIR, "ppo_belief_episodes.csv"))
    e = e[e["H"] == 180]
    parts, picks = [], {}
    for d in sorted(e["driver"].unique()):
        rest = e[e["driver"] != d]
        picks[d] = max(e["cost"].unique(), key=lambda c: bal(*rest[rest["cost"] == c][["y", "label"]].to_numpy(bool).T))
        parts.append(e[(e["driver"] == d) & (e["cost"] == picks[d])])
    o = pd.read_csv(os.path.join(DATA_DIR, "ppo_after_watched_mem_cars.csv"))
    o = o[o["test"] == "UAH"]
    o = pd.DataFrame({"trip": o["car"].str.split("@").str[0], "y": o["true"] == "aggressive", "label": o["ppo"] == "aggressive",
                      "seconds": o["seconds"], "seed": 0})
    sets = {"agent before": o, "agent with belief, cost chosen on the other drivers": pd.concat(parts)}
    sets.update({f"agent with belief, cost {c:g}": e[e["cost"] == c] for c in sorted(e["cost"].unique())})
    trips = [np.unique(o["trip"][o["y"]]), np.unique(o["trip"][~o["y"]])]
    rng = np.random.default_rng(0)
    draws = [np.concatenate([rng.choice(t, len(t)) for t in trips]) for _ in range(2000)]
    count = pd.DataFrame({i: pd.Series(d).value_counts() for i, d in enumerate(draws)}).fillna(0)
    boot, rows = {}, []
    for k, x in sets.items():
        y, p, w = x["y"].to_numpy(bool), x["label"].to_numpy(bool), count.reindex(x["trip"]).fillna(0).to_numpy()
        boot[k] = np.array([bal(y, p, w[:, i]) for i in range(w.shape[1])])
        d = boot[k] - boot["agent before"]
        rows.append({"agent": k, "balanced_accuracy": bal(y, p), "low": np.percentile(boot[k], 2.5), "high": np.percentile(boot[k], 97.5),
                     "seconds": x["seconds"].mean(), "gain": bal(y, p) - rows[0]["balanced_accuracy"] if rows else 0.0,
                     "gain_low": np.percentile(d, 2.5), "gain_high": np.percentile(d, 97.5)})
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(DATA_DIR, "ppo_belief_summary.csv"), index=False)
    print(r.round(3).to_string(index=False))
    print("cost chosen for each driver:", picks)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main()
