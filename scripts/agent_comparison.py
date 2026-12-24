"""
Does the decision when to stop add anything? The agent of scripts/ppo_ai_opt.py against two rules without learning, both
reading the same AI_opt(n) on the same unseen UAH drivers and matched to the agent in mean watching time (no labels used).

    python scripts/agent_comparison.py   -> data/agent_comparison.csv, data/ppo_november_episodes.csv

fixed    label every driver after the same number of seconds, the mean of the agent
limit    label as soon as |log odds| passes a limit, checked every second; the limit gives the same mean time. Against the
         final agent (at_least 5) the limit also waits for 5 s
before   the agent of November, corrected (scripts/ppo_after.py, ppo_after_seeds.py: watched_mem, kappa 5, seeds 0 to 2)
All of them start every 10 s of each trip (2,031 starts).
Intervals of the difference in balanced accuracy: whole trips resampled 2,000 times, all seeds of a trip together.
"""
import os
import sys
import warnings
from multiprocessing import get_context

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ppo_ai_opt as pa  # noqa: E402
from paths import DATA_DIR  # noqa: E402
from ppo_belief_summary import bal  # noqa: E402


def november(job):
    """the saved agents of November on every start of one driver"""
    driver, seed = job
    warnings.simplefilter("ignore")
    import torch
    import ppo_after as old
    from stable_baselines3 import PPO
    torch.set_num_threads(1)
    old.VARIANT, old.KAPPA = "watched_mem", 5.0
    m = PPO.load(os.path.join(DATA_DIR, f"ppo_after_lodo_{driver}_watched_mem{f'_k5_s{seed}' if seed else ''}.zip"))
    seqs = [dict(s, t0_piece=a, trip=f"{s['trip']}@{a}") for s in old.load_uah() if s["group"] == driver
            for a in range(0, len(s["terms"]) - 30 + 1, pa.EVERY)]
    e = old.label_all(m, seqs)
    return pd.DataFrame({"seed": seed, "trip": e["car"].str.split("@").str[0], "start": e["car"].str.split("@").str[1].astype(int),
                         "y": e["true"] == "aggressive", "label": e["ppo"] == "aggressive", "seconds": e["seconds"]})


def main():
    trips = pa.pb.load(extra=True)
    P, meta = [], []                                             # log odds of every start after 1, 2, ... 180 s
    for d in sorted({s["driver"] for s in trips}):
        m = pa.AIOpt([s for s in trips if s["driver"] != d])
        for s in (s for s in trips if s["driver"] == d):
            for a in range(0, s["T"] - 30 + 1, pa.EVERY):
                b = np.array([m(pa.seen(s, a, n), n) for n in range(1, min(180, s["T"] - a) + 1)])
                P.append(np.r_[b, np.full(180 - len(b), np.nan)])
                meta.append((s["trip"], a, s["y"], len(b)))
    P, meta = np.array(P), pd.DataFrame(meta, columns=["trip", "start", "y", "n"])

    def rule(stop):
        k = np.minimum(stop, meta["n"].to_numpy())
        return meta.assign(seconds=k, label=P[np.arange(len(P)), k - 1] > 0)

    def limit(theta, H, least):
        over = np.abs(np.nan_to_num(P[:, :H])) >= theta
        over[:, :least - 1] = False
        return rule(np.where(over.any(1), over.argmax(1) + 1, H))

    y = meta.drop_duplicates("trip").set_index("trip")["y"]
    rng = np.random.default_rng(0)
    draws = [np.concatenate([rng.choice(t, len(t)) for t in (y.index[y], y.index[~y])]) for _ in range(2000)]
    count = pd.DataFrame({i: pd.Series(d).value_counts() for i, d in enumerate(draws)}).reindex(y.index).fillna(0).to_numpy()

    def boot(x):
        g = (x["y"] == x["label"]).groupby(x["trip"])
        right, size, k = g.sum().reindex(y.index).to_numpy(), g.size().reindex(y.index).to_numpy(), y.to_numpy(bool)
        return 0.5 * sum((count[q] * right[q, None]).sum(0) / (count[q] * size[q, None]).sum(0) for q in (k, ~k))

    e = pd.read_csv(os.path.join(DATA_DIR, "ppo_ai_opt_episodes.csv"))
    with get_context("spawn").Pool(6) as pool:
        o = pd.concat(pool.map(november, [(f"D{d}", s) for s in range(3) for d in range(1, 7)], chunksize=1))
    o.to_csv(os.path.join(DATA_DIR, "ppo_november_episodes.csv"), index=False)
    print("November agent, balanced accuracy per seed", [round(bal(*g[["y", "label"]].to_numpy(bool).T), 4) for _, g in o.groupby("seed")],
          "seconds", round(o["seconds"].mean(), 1), "95% interval", np.percentile(boot(o), [2.5, 97.5]).round(3))
    q = o[o["start"] % 60 == 0]
    print("  the same on one start per minute", round(np.mean([bal(*g[["y", "label"]].to_numpy(bool).T) for _, g in q.groupby("seed")]), 4), len(q))
    rows = []
    for H, c, least, g in [(H, c, 1, g) for (H, c), g in e.groupby(["H", "cost"])] + [(*pa.FINAL, pa.LEAST, pa.final_rule(e))]:
        T = g["seconds"].mean()
        grid = np.linspace(0.05, 6, 400)
        times = np.array([limit(t, H, least)["seconds"].mean() for t in grid])
        theta = grid[np.abs(times - T).argmin()]
        others = {"fixed": rule(np.full(len(P), int(round(T)))), "limit": limit(theta, H, least), "before": o}
        A, base = boot(g), bal(g["y"].to_numpy(bool), g["label"].to_numpy(bool))
        for k, x in others.items():
            v, d = bal(x["y"].to_numpy(bool), x["label"].to_numpy(bool)), A - boot(x)
            rows.append({"deadline": H, "cost": c, "at_least": least, "agent": base, "agent_seconds": T, "against": k, "other": v,
                         "other_seconds": x["seconds"].mean(),
                         "limit_p": 1 / (1 + np.exp(-theta)) if k == "limit" else np.nan, "gain": base - v, "low": np.percentile(d, 2.5), "high": np.percentile(d, 97.5)})
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(DATA_DIR, "agent_comparison.csv"), index=False)
    print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main()
