"""
AI_opt and the labelling agent as one system: AI_opt says how aggressive the driver looks, PPO decides when that is
enough.

    python scripts/ppo_ai_opt.py [--steps 400000] [--workers 6] [--seeds 3] [--reuse]      (--reuse: test saved agents)

    signals of the watched seconds -> inputs of AI_opt -> AI_opt(n), log odds of "aggressive" -> PPO: watch on or label

AI_opt(n) is the logistic regression of AI_opt on the n seconds watched so far (scripts/decision_time.py): the four index
terms, time 15% over the limit, headway under 0.5 s, brakes over 0.19 g, accelerations over 0.12 g, plus jerk and
sideways acceleration. The agent has no classifier of its own. scripts/ppo_belief.py used a separate one.
State     AI_opt(n), its change since the last look, seconds watched, the ten inputs of AI_opt(n), danger of the last
          10 s, road type
Actions, reward, training drivers and test as in scripts/ppo_belief.py. When the deadline H is reached AI_opt(n) decides.
Outputs data/ppo_ai_opt.csv, data/ppo_ai_opt_episodes.csv
"""
import argparse
import os
import sys
import warnings
from multiprocessing import get_context

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ppo_belief as pb  # noqa: E402
from decision_time import AI_OPT, JERK  # noqa: E402
from paths import DATA_DIR  # noqa: E402

COLS = AI_OPT + JERK
SETTINGS = [(30, 0.002), (30, 0.0005), (60, 0.0005), (180, 0.00025)]


def seen(s, a, n):
    c = s["n"][a + n] - s["n"][a]
    return np.where(c > 0, (s["sum"][a + n] - s["sum"][a]) / np.maximum(c, 1), 0.0)[COLS]


class AIOpt(pb.Belief):
    """AI_opt(n): the same regression as pb.Belief, fitted on the inputs of AI_opt"""

    def __init__(self, trips):
        old, pb.seen = pb.seen, seen
        try:
            super().__init__(trips)
        finally:
            pb.seen = old


def crossfit(trips):
    return {d: AIOpt([s for s in trips if s["driver"] != d]) for d in {s["driver"] for s in trips}}


class Env(pb.Env):
    def _obs(self):
        m = seen(self.s, self.a, self.n)
        b = self.beliefs[self.s["driver"]](m, self.n)
        o = np.r_[b / 2, (b - self.last) / 2, self.n / 60, m,
                  self.s["danger"][self.a + max(0, self.n - 10):self.a + self.n].max(), self.s["road"]]
        self.last, self.b = b, b
        return o.astype(np.float32)


def run(job):
    driver, H, cost, seed, steps, reuse = job
    warnings.simplefilter("ignore")
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(1)
    trips = pb.load(extra=True)
    tr, te = [s for s in trips if s["driver"] != driver], [s for s in trips if s["driver"] == driver]
    path = os.path.join(DATA_DIR, f"ppo_ai_opt_{driver}_H{H}_c{cost:g}_s{seed}.zip")
    if reuse and os.path.exists(path):
        m = PPO.load(path)
    else:
        m = PPO("MlpPolicy", Env(tr, crossfit(tr), H, cost), seed=seed, verbose=0, ent_coef=0.01, n_steps=4096,
                batch_size=512, gamma=1.0)
        with torch.no_grad():
            m.policy.action_net.bias[:len(pb.WAITS)] += 2.0
        m.learn(total_timesteps=steps)
        m.save(path)
    test = Env(te, {driver: AIOpt(tr)}, H, cost)
    rows = []
    for i, s in enumerate(te):
        for a in range(0, s["T"] - 30 + 1, 60):
            obs, _ = test.reset(options={"i": i, "a": a})
            done = False
            while not done:
                obs, _, done, _, info = test.step(int(m.predict(obs, deterministic=True)[0]))
            rows.append({"H": H, "cost": cost, "seed": seed, "trip": s["trip"], "driver": driver, "start": a, "y": s["y"],
                         "label": info["label"], "seconds": info["seconds"], "ai_opt": test.b})
    print(driver, H, cost, seed, "done", flush=True)
    return rows


def intervals(e):
    """whole trips resampled 2,000 times, all seeds of a trip together"""
    y, p = e["y"].to_numpy(bool), e["label"].to_numpy(bool)
    names, rng = [np.unique(e["trip"][y]), np.unique(e["trip"][~y])], np.random.default_rng(0)
    B = []
    for _ in range(2000):
        w = pd.Series(np.concatenate([rng.choice(c, len(c)) for c in names])).value_counts().reindex(e["trip"]).fillna(0).to_numpy()
        B.append(0.5 * (np.average(p[y], weights=w[y]) + np.average(~p[~y], weights=w[~y])))
    return np.percentile(B, [2.5, 97.5])


def main(steps, workers, seeds, reuse=False):
    jobs = [(f"D{d}", H, c, s, steps, reuse) for H, c in SETTINGS for s in range(seeds) for d in range(1, 7)]
    with get_context("spawn").Pool(workers) as pool:
        e = pd.DataFrame([r for x in pool.imap(run, jobs) for r in x])
    e.to_csv(os.path.join(DATA_DIR, "ppo_ai_opt_episodes.csv"), index=False)
    out = []
    for (H, c), g in e.groupby(["H", "cost"]):
        per = np.array([pb.bal(x) for _, x in g.groupby("seed")])
        lo, hi = intervals(g)
        out.append({"deadline": H, "cost": c, "balanced_accuracy": per.mean(), "sd": per.std(ddof=1) if len(per) > 1 else np.nan,
                    "low": lo, "high": hi, "seconds": g["seconds"].mean(), "median_seconds": g["seconds"].median(),
                    "aggressive_caught": g["label"][g["y"]].mean(), "normal_correct": (~g["label"][~g["y"]]).mean(),
                    "same_as_ai_opt": (g["label"] == (g["ai_opt"] > 0)).mean()})
    out = pd.DataFrame(out)
    out.to_csv(os.path.join(DATA_DIR, "ppo_ai_opt.csv"), index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=400_000)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--reuse", action="store_true")
    a = p.parse_args()
    main(a.steps, a.workers, a.seeds, a.reuse)
