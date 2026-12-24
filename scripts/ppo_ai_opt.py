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
Final     deadline 60 s, cost 0.0005, and no label before 5 s: an earlier label is held back and AI_opt(5) gives it (final_rule)
Test      every driver held out in turn, an episode starts every 10 s of each trip (2,031 starts)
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
from decision_time import AI_OPT, EVERY, JERK  # noqa: E402
from paths import DATA_DIR  # noqa: E402

COLS = AI_OPT + JERK
SETTINGS = [(30, 0.002), (30, 0.0005), (60, 0.0005), (180, 0.00025)]
FINAL, LEAST = (60, 0.0005), 5                      # the final agent answers after 5 to 60 s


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
    belief = {driver: AIOpt(tr)}
    starts = [(i, a) for i, s in enumerate(te) for a in range(0, s["T"] - 30 + 1, EVERY)]
    envs = [Env(te, belief, H, cost) for _ in starts]
    obs = [e.reset(options={"i": i, "a": a})[0] for e, (i, a) in zip(envs, starts)]
    rows, live = [None] * len(starts), list(range(len(starts)))
    while live:                                                    # all episodes side by side, one forward pass per look
        act, still = m.predict(np.array([obs[k] for k in live]), deterministic=True)[0], []
        for k, x in zip(live, act):
            obs[k], _, done, _, info = envs[k].step(int(x))
            if done:
                s = te[starts[k][0]]
                rows[k] = {"H": H, "cost": cost, "seed": seed, "trip": s["trip"], "driver": driver, "start": starts[k][1],
                           "y": s["y"], "label": info["label"], "seconds": info["seconds"], "ai_opt": envs[k].b,
                           "ai_opt_5": belief[driver](seen(s, starts[k][1], LEAST), LEAST)}
            else:
                still.append(k)
        live = still
    print(driver, H, cost, seed, "done", flush=True)
    return rows


def final_rule(e):
    """episodes of the final agent: labels that came before 5 s are given by AI_opt(5) at second 5"""
    e = e[(e["H"] == FINAL[0]) & np.isclose(e["cost"], FINAL[1])].copy()
    early = e["seconds"] < LEAST
    e["label"] = np.where(early, e["ai_opt_5"] > 0, e["label"]).astype(bool)
    e["ai_opt"] = np.where(early, e["ai_opt_5"], e["ai_opt"])
    e["seconds"] = np.maximum(e["seconds"], LEAST)
    return e


def intervals(e):
    """whole trips resampled 2,000 times, all seeds of a trip together"""
    y, g = e["y"].to_numpy(bool), (e["y"] == e["label"]).groupby(e["trip"])
    right, size = g.sum(), g.size()
    names, rng = [np.unique(e["trip"][y]), np.unique(e["trip"][~y])], np.random.default_rng(0)
    B = []
    for _ in range(2000):
        a, n = [rng.choice(c, len(c)) for c in names]
        B.append(0.5 * (right[a].sum() / size[a].sum() + right[n].sum() / size[n].sum()))
    return np.percentile(B, [2.5, 97.5])


def main(steps, workers, seeds, reuse=False):
    jobs = [(f"D{d}", H, c, s, steps, reuse) for H, c in SETTINGS for s in range(seeds) for d in range(1, 7)]
    with get_context("spawn").Pool(workers) as pool:
        e = pd.DataFrame([r for x in pool.imap(run, jobs) for r in x])
    e.to_csv(os.path.join(DATA_DIR, "ppo_ai_opt_episodes.csv"), index=False)
    out = []
    for H, c, least, g in [(H, c, 1, g) for (H, c), g in e.groupby(["H", "cost"])] + [(*FINAL, LEAST, final_rule(e))]:
        per = np.array([pb.bal(x) for _, x in g.groupby("seed")])
        lo, hi = intervals(g)
        out.append({"deadline": H, "cost": c, "at_least": least, "balanced_accuracy": per.mean(), "sd": per.std(ddof=1) if len(per) > 1 else np.nan,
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
