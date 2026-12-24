"""
The labelling agent with a belief: PPO decides only when to stop, a classifier supplies how likely "aggressive" is.

    python scripts/ppo_belief.py [--steps 400000] [--workers 6] [--seeds 3] [--reuse]      (--reuse: test saved agents)

Why: after 17 s, the mean watching time of scripts/ppo_after.py, no method labels an unseen UAH driver much better than
82% (fixed window classifier below); after 90 s or more it is about 92%. The agent therefore needs more time, and a
state that says how sure it can be. In optimal stopping the posterior probability is a sufficient state (Wald 1947).

State     belief (log odds of a logistic regression on the seconds watched so far), its change over the last wait,
          seconds watched, running means of the four index terms, of the two DriveSafe shares, of jerk and of lateral
          acceleration, danger of the last 10 s, road type
Belief    one logistic regression per length of observation (KNOTS). For the training drivers it is always computed by
          a classifier that did not see that driver, so the agent learns how far a belief can be trusted
Actions   wait 1, 5 or 15 s, label normal, label aggressive. Horizon 180 s
Reward    as in scripts/ppo_after.py: -c (1 + 5 d) per second, +1 correct, -1 false alarm, -(1 + 2 D) aggressive missed
Memory    only seconds the agent has watched. Nothing before the start of the episode enters the state
Test      every driver held out in turn, episodes start every 60 s of each trip (the 346 pieces of ppo_after.py)
Baselines a classifier after a fixed time, and a rule that stops when the belief passes a limit fitted on the training
          drivers (no reinforcement learning)
Outputs data/ppo_belief.csv, data/ppo_belief_episodes.csv
"""
import argparse
import os
import sys
import warnings
from multiprocessing import get_context

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA_DIR  # noqa: E402
from model.final_index import ALPHA, closeness  # noqa: E402

KNOTS = [1, 2, 3, 5, 8, 12, 17, 25, 35, 50, 70, 100, 140, 180]
WAITS = (1, 5, 15)
KAPPA, MU = 5.0, 2.0
SETTINGS = [(60, 0.002), (180, 0.002), (180, 0.001), (180, 0.0005), (180, 0.00025)]


def load(extra=False):
    """per trip: cumulative sums of the known values of every signal, so any stretch is averaged in one step.
    extra: two more columns, brakes over 0.19 g and accelerations over 0.12 g (the cues of AI_opt), and the acts"""
    from datasets.uah import find_trips
    from signal_study import UAH_ROOT, raw_trip
    from datasets.signals import add_signals
    from env.labeling_ref import danger_per_second
    u = pd.read_csv(os.path.join(DATA_DIR, "clean", "uah.csv.gz"))
    u = u[(u["speed_kmh"] >= 5) & u["label"].isin(["aggressive", "normal"])].sort_values(["vid", "t"])
    u = add_signals(u)
    u["danger"] = danger_per_second(u)
    paths = {x["trip"]: x["path"] for x in find_trips(UAH_ROOT)}
    out = []
    for vid, g in u.groupby("vid"):
        t, v, a, gap, lane, lim = (g[c].to_numpy(float) for c in
                                   ("t", "speed_kmh", "accel", "gap_m", "wave_m", "speed_limit_kmh"))
        thw = gap / np.maximum(v / 3.6, 0.5)
        jerk = np.r_[0.0, np.abs(np.diff(a)) / np.maximum(np.diff(t), 1.0)]
        tg, lat, _ = raw_trip(paths[vid])
        ok = np.isfinite(lat)
        lat = np.interp(t, tg[ok], lat[ok])
        env = g["environment"].iloc[0]
        X = np.c_[np.minimum(v / 150, 1) ** 2, np.minimum(np.abs(a) / 5, 1), closeness(gap, v / 3.6, ALPHA[env]),
                  np.minimum(np.abs(lane) / 1.5, 1), np.where(lim > 0, (v > 1.15 * lim).astype(float), np.nan),
                  np.where(np.isnan(thw), 0.0, thw < 0.5), np.minimum(jerk, 1), np.minimum(lat / 3, 1),
                  np.where(lim > 0, np.clip((v - lim) / lim, -0.5, 0.5), np.nan), a ** 2 / 4, np.minimum(jerk, 2) ** 2]
        if extra:
            X = np.c_[X, a < -0.19 * 9.81, a > 0.12 * 9.81]
        k = ~np.isnan(X)
        z = np.zeros((1, X.shape[1]))
        out.append({"trip": vid, "driver": g["group"].iloc[0], "y": bool(g["label"].iloc[0] == "aggressive"),
                    "road": 1.0 if env == "highway" else 0.0, "T": len(X), "sum": np.r_[z, np.cumsum(np.where(k, X, 0), 0)],
                    "n": np.r_[z, np.cumsum(k, 0)], "danger": g["danger"].to_numpy(float)})
        if extra:
            from model.driver_state import EDGE_M, HARSH, HEADWAY_S, OVER
            out[-1]["acts"] = np.c_[thw < HEADWAY_S, (lim > 0) & (v > (1 + OVER) * lim), np.abs(a) > HARSH, np.abs(lane) > EDGE_M]
    return out


def seen(s, a, n):
    """running means of the signals over seconds a to a + n, and the share of seconds with a car ahead"""
    c = s["n"][a + n] - s["n"][a]
    m = np.where(c > 0, (s["sum"][a + n] - s["sum"][a]) / np.maximum(c, 1), 0.0)
    m[9:] = np.sqrt(m[9:])
    return np.r_[m, c[2] / n, s["road"]]


class Belief:
    """one regularised logistic regression per length of observation, both classes with the same total weight"""

    def __init__(self, trips, l2=1e-2):
        self.w = {}
        for n in KNOTS:
            rows = [(seen(s, a, n), s["y"]) for s in trips for a in range(0, s["T"] - n + 1, 10)]
            X, y = np.array([r[0] for r in rows]), np.array([r[1] for r in rows], float)
            mu, sd = X.mean(0), X.std(0) + 1e-6
            A = np.c_[np.ones(len(X)), (X - mu) / sd]
            sw = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
            b = np.zeros(A.shape[1])
            for _ in range(20):
                p = 1 / (1 + np.exp(-np.clip(A @ b, -30, 30)))
                H = A.T @ (A * (sw * p * (1 - p))[:, None]) + l2 * len(A) * np.eye(len(b))
                b += np.linalg.solve(H, A.T @ (sw * (y - p)) - l2 * len(A) * b)
            self.w[n] = (b[0] - (b[1:] * mu / sd).sum(), b[1:] / sd)
        self.knot = np.array([max(k for k in KNOTS if k <= max(n, 1)) for n in range(KNOTS[-1] + 1)])

    def __call__(self, m, n):
        b0, b = self.w[self.knot[min(n, KNOTS[-1])]]
        return float(np.clip(b0 + b @ m, -6, 6))


class Env(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, trips, beliefs, horizon, cost):
        self.trips, self.beliefs, self.H, self.c = trips, beliefs, horizon, cost
        self.by = [[i for i, s in enumerate(trips) if s["y"] == k] for k in (False, True)]
        self.action_space = spaces.Discrete(len(WAITS) + 2)
        self.observation_space = spaces.Box(-6.0, 6.0, shape=(15,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if options:
            self.i, self.a = options["i"], options["a"]
        else:
            pool = self.by[self.np_random.integers(2)]
            self.i = pool[self.np_random.integers(len(pool))]
            self.a = int(self.np_random.integers(max(self.trips[self.i]["T"] - self.H, 0) + 1))
        self.s = self.trips[self.i]
        self.n, self.last = 1, 0.0
        self.end = min(self.H, self.s["T"] - self.a)
        return self._obs(), {}

    def _obs(self):
        m = seen(self.s, self.a, self.n)
        b = self.beliefs[self.s["driver"]](m, self.n)
        o = np.r_[b / 2, (b - self.last) / 2, self.n / 60, m[:9], m[11],
                  self.s["danger"][self.a + max(0, self.n - 10):self.a + self.n].max(), self.s["road"]]
        self.last, self.b = b, b
        return o.astype(np.float32)

    def step(self, action):
        s, info = self.s, {"seconds": self.n}
        if action < len(WAITS) and self.n < self.end:
            k = min(WAITS[action], self.end - self.n)
            d = s["danger"][self.a + self.n:self.a + self.n + k]
            self.n += k
            return self._obs(), -float((self.c * (1 + KAPPA * d)).sum()), False, False, info
        if action < len(WAITS):                                    # nothing left to watch: the belief decides
            label, r = self.b > 0, -1.0
        else:
            label, r = action == len(WAITS) + 1, None
        info["label"] = bool(label)
        if r is None:
            r = 1.0 if label == s["y"] else -(1 + MU * s["danger"][self.a:self.a + self.n].max()) if s["y"] else -1.0
        return self._obs(), float(r), True, False, info


def crossfit(trips):
    """belief of each training driver from a classifier fitted on the other training drivers"""
    return {d: Belief([s for s in trips if s["driver"] != d]) for d in {s["driver"] for s in trips}}


def run(job):
    driver, H, cost, seed, steps, reuse = job
    warnings.simplefilter("ignore")
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(1)
    trips = load()
    tr, te = [s for s in trips if s["driver"] != driver], [s for s in trips if s["driver"] == driver]
    path = os.path.join(DATA_DIR, f"ppo_belief_{driver}_H{H}_c{cost:g}_s{seed}.zip")
    if reuse and os.path.exists(path):
        m = PPO.load(path)
    else:
        env = Env(tr, crossfit(tr), H, cost)
        m = PPO("MlpPolicy", env, seed=seed, verbose=0, ent_coef=0.01, n_steps=4096, batch_size=512, gamma=1.0)
        with torch.no_grad():
            m.policy.action_net.bias[:len(WAITS)] += 2.0
        m.learn(total_timesteps=steps)
        m.save(path)
    test = Env(te, {driver: Belief(tr)}, H, cost)
    rows = []
    for i, s in enumerate(te):
        for a in range(0, s["T"] - 30 + 1, 60):
            obs, _ = test.reset(options={"i": i, "a": a})
            done = False
            while not done:
                obs, _, done, _, info = test.step(int(m.predict(obs, deterministic=True)[0]))
            rows.append({"H": H, "cost": cost, "seed": seed, "trip": s["trip"], "driver": driver, "start": a, "y": s["y"],
                         "label": info["label"], "seconds": info["seconds"]})
    print(driver, H, cost, seed, "done", flush=True)
    return rows


def bal(g):
    return 0.5 * (g["label"][g["y"]].mean() + (~g["label"][~g["y"]]).mean())


def baselines():
    trips = load()
    rows = []
    for d in sorted({s["driver"] for s in trips}):
        tr, te = [s for s in trips if s["driver"] != d], [s for s in trips if s["driver"] == d]
        cf, bel = crossfit(tr), Belief(tr)
        path = lambda s, f: [[f(seen(s, a, min(n, s["T"] - a)), min(n, s["T"] - a)) for n in KNOTS]  # noqa: E731
                             for a in range(0, s["T"] - 30 + 1, 60)]
        P = np.concatenate([path(s, cf[s["driver"]]) for s in tr])
        y = np.concatenate([[s["y"]] * len(range(0, s["T"] - 30 + 1, 60)) for s in tr])
        Q, yt = np.concatenate([path(s, bel) for s in te]), np.concatenate([[s["y"]] * len(range(0, s["T"] - 30 + 1, 60)) for s in te])
        for j, n in enumerate(KNOTS):
            rows += [{"method": f"fixed {n} s", "y": bool(b), "label": bool(q[j] > 0), "seconds": n} for q, b in zip(Q, yt)]
        for cost in (0.002, 0.001, 0.0005):
            def go(Z, h):
                hit = np.abs(Z) > h
                hit[:, -1] = True
                j = hit.argmax(1)
                return Z[np.arange(len(Z)), j] > 0, np.array(KNOTS)[j]

            def value(h):
                lab, sec = go(P, h)
                ok = lab == y
                return np.mean(np.where(ok, 1.0, -1.0) * np.where(y, 0.5 / y.mean(), 0.5 / (1 - y.mean())) - cost * sec)
            h = max(np.arange(0, 6, 0.25), key=value)
            lab, sec = go(Q, h)
            rows += [{"method": f"belief limit, cost {cost:g}", "y": bool(b), "label": bool(l), "seconds": int(c)} for b, l, c in zip(yt, lab, sec)]
    r = pd.DataFrame(rows)
    return pd.DataFrame([{"method": k, "balanced_accuracy": bal(g), "seconds": g["seconds"].mean()}
                         for k, g in r.groupby("method", sort=False)])


def main(steps, workers, seeds, reuse=False):
    base = baselines()
    print(base.round(3).to_string(index=False), flush=True)
    jobs = [(f"D{d}", H, c, s, steps, reuse) for H, c in SETTINGS[::-1] for s in range(seeds) for d in range(1, 7)]
    with get_context("spawn").Pool(workers) as pool:
        rows = [r for x in pool.imap(run, jobs) for r in x]
    e = pd.DataFrame(rows)
    e.to_csv(os.path.join(DATA_DIR, "ppo_belief_episodes.csv"), index=False)
    out = []
    for (H, c), g in e.groupby(["H", "cost"]):
        per = np.array([bal(x) for _, x in g.groupby("seed")])
        vote = g.groupby(["trip", "start"]).agg(y=("y", "first"), label=("label", "mean")).assign(label=lambda x: x["label"] > 0.5)
        out.append({"method": f"PPO with belief, up to {H} s, cost {c:g}", "balanced_accuracy": per.mean(), "sd": per.std(ddof=1) if len(per) > 1 else np.nan,
                    "seconds": g["seconds"].mean(), "vote_of_seeds": bal(vote), "aggressive_caught": g["label"][g["y"]].mean(),
                    "normal_correct": (~g["label"][~g["y"]]).mean()})
    out = pd.concat([base, pd.DataFrame(out)])
    out.to_csv(os.path.join(DATA_DIR, "ppo_belief.csv"), index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=400_000)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--reuse", action="store_true")
    a = p.parse_args()
    main(a.steps, a.workers, a.seeds, a.reuse)
