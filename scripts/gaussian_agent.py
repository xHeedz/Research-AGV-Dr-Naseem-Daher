"""
Gaussian output (mean + spread, no cut-offs) on the continuous planted drivers (scripts/continuous_drivers.py):
every second, an estimate of the driver's true aggressiveness z (0 to 1) with a confidence band.

    python scripts/gaussian_agent.py [--steps 1000000] [--seeds 0 1]

Three ways to produce (mu, sigma) from the same state (env/labeling_ref.py, extended state with road type):
  PPO Gaussian      reinforcement learning, action = (mu, sigma), reward = Gaussian log likelihood of z
                    (env/gaussian_ref.py), gamma 0 (each second is scored on its own)
  direct (NLL)      the same objective trained directly: a 64 x 64 network minimising the Gaussian negative log
                    likelihood on (state, z) pairs from the training cars
  formula + calib.  mu = linear map of the reference score so far (fitted on the training cars), sigma = spread of
                    the training residuals after the same number of seconds
Train seeds 0 to 6, test seeds 7 to 9 (every car from its first second, up to 60 s).
Metrics after 5, 10, 30 and 60 s: Spearman rank correlation of mu with z, mean absolute error, mean sigma, share of
cars whose z lies inside mu +- 1.645 sigma (90% band; well calibrated = 0.90), mean log likelihood.
Outputs data/gaussian_agent.csv, data/gaussian_traces.csv.gz (every test car, every second, every method).
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA_DIR  # noqa: E402
from env.gaussian_ref import GaussianEnv, decode, gauss_loglik  # noqa: E402
from env.labeling_ref import sequences_from_clean  # noqa: E402
from fsm_vs_joint import JOINT  # noqa: E402

TEST_SEEDS = (7, 8, 9)
HORIZON = 60
CHECK = (5, 10, 30, 60)
Z90 = 1.645


def load():
    d = pd.read_csv(os.path.join(DATA_DIR, "clean", "continuous.csv.gz"))
    z = d.groupby("vid")["z"].first()
    seqs = sequences_from_clean(d, extended=True)
    for s in seqs:
        s["z"] = float(z[s["trip"]])
    return seqs


def walk(seqs, act=None, offsets=(0,)):
    """(obs, z, seconds, car index) for every car, start offset and second; act(obs) -> (mu, sigma) arrays if given"""
    env = GaussianEnv(seqs, JOINT, HORIZON)
    rows, obs_all = [], []
    for i in range(len(env.sequences)):
        for o in offsets:
            if o and len(env.sequences[i]["terms"]) - o < HORIZON:
                continue
            obs, _ = env.reset(options={"seq": i, "t0": o})
            done = False
            while not done:
                obs_all.append(obs)
                n = env.n
                obs, _, done, _, _ = env.step(np.zeros(2))
                rows.append((i, n, env.sequences[i]["z"], env.sequences[i]["environment"]))
    X = np.array(obs_all, dtype=np.float32)
    meta = pd.DataFrame(rows, columns=["car", "seconds", "z", "environment"])
    return X, meta


class Net(torch.nn.Module):
    def __init__(self, k):
        super().__init__()
        self.f = torch.nn.Sequential(torch.nn.Linear(k, 64), torch.nn.Tanh(), torch.nn.Linear(64, 64), torch.nn.Tanh(),
                                     torch.nn.Linear(64, 2))

    def forward(self, x):
        o = self.f(x)
        return torch.sigmoid(o[:, 0]), torch.nn.functional.softplus(o[:, 1]) + 0.01


def train_direct(X, z, seed, epochs=30):
    torch.manual_seed(seed)
    net = Net(X.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    Xt, zt = torch.tensor(X), torch.tensor(z, dtype=torch.float32)
    for _ in range(epochs):
        perm = torch.randperm(len(Xt))
        for b in range(0, len(Xt), 2048):
            j = perm[b:b + 2048]
            mu, sd = net(Xt[j])
            loss = (0.5 * ((zt[j] - mu) / sd) ** 2 + torch.log(sd)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return lambda x: tuple(v.detach().numpy() for v in net(torch.tensor(x)))


def train_formula(X, meta):
    s = X[:, JOINT.index("score_run")]
    A = np.c_[np.ones_like(s), s]
    b = np.linalg.lstsq(A, meta["z"].to_numpy(), rcond=None)[0]
    res = meta["z"].to_numpy() - A @ b
    sd = pd.Series(res).groupby(meta["seconds"].to_numpy()).std()

    def act(x, seconds):
        return np.clip(b[0] + b[1] * x[:, JOINT.index("score_run")], 0, 1), sd.reindex(seconds).ffill().to_numpy()
    return act, b


def metrics(m):
    out = []
    for n in CHECK:
        g = m[m["seconds"] == n]
        if not len(g):
            continue
        out.append({"seconds": n, "cars": len(g), "spearman": float(g["mu"].rank().corr(g["z"].rank())),
                    "mae": float((g["mu"] - g["z"]).abs().mean()), "mean_sigma": float(g["sigma"].mean()),
                    "coverage90": float(((g["z"] - g["mu"]).abs() <= Z90 * g["sigma"]).mean()),
                    "loglik": float(gauss_loglik(g["z"], g["mu"], g["sigma"]).mean())})
    return out


def main(steps, seeds):
    from stable_baselines3 import PPO
    seqs = load()
    train = [s for s in seqs if s["group"] not in TEST_SEEDS]
    test = [s for s in seqs if s["group"] in TEST_SEEDS]
    print(f"train {len(train)} cars, test {len(test)} cars", flush=True)
    Xtr, mtr = walk(train, offsets=(0, 20, 40))
    Xte, mte = walk(test)
    rng = np.random.default_rng(0)
    pick = rng.permutation(len(Xtr))[:400_000]
    rows, traces = [], []

    f_act, b = train_formula(Xtr[pick], mtr.iloc[pick].reset_index(drop=True))
    mu, sd = f_act(Xte, mte["seconds"].to_numpy())
    traces.append(mte.assign(method="formula + calibration", seed=0, mu=mu, sigma=sd))
    for seed in seeds:
        t = time.time()
        d_act = train_direct(Xtr[pick], mtr["z"].to_numpy()[pick].astype(np.float32), seed)
        mu, sd = d_act(Xte)
        traces.append(mte.assign(method="direct (NLL)", seed=seed, mu=mu, sigma=sd))
        print(f"direct seed {seed}: {time.time() - t:.0f} s", flush=True)
        t = time.time()
        model = PPO("MlpPolicy", GaussianEnv(train, JOINT, HORIZON), seed=seed, verbose=0, gamma=0.0, n_steps=4096,
                    batch_size=512, ent_coef=0.0)
        model.learn(total_timesteps=steps)
        a, _ = model.predict(Xte, deterministic=True)
        mu, sd = decode(a)
        traces.append(mte.assign(method="PPO Gaussian", seed=seed, mu=mu, sigma=sd))
        print(f"PPO seed {seed}: {time.time() - t:.0f} s", flush=True)
    tr = pd.concat(traces, ignore_index=True)
    for (method, seed), g in tr.groupby(["method", "seed"]):
        rows += [{"method": method, "seed": seed, "environment": "all", **r} for r in metrics(g)]
        for env, h in g.groupby("environment"):
            rows += [{"method": method, "seed": seed, "environment": env, **r} for r in metrics(h) if r["seconds"] == 60]
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(DATA_DIR, "gaussian_agent.csv"), index=False)
    tr.to_csv(os.path.join(DATA_DIR, "gaussian_traces.csv.gz"), index=False)
    with pd.option_context("display.width", 200):
        print(res[res["environment"] == "all"].groupby(["method", "seconds"])[
            ["spearman", "mae", "mean_sigma", "coverage90", "loglik"]].mean().round(3).to_string())


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    a = p.parse_args()
    main(a.steps, a.seeds)
