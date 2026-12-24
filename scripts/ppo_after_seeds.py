"""
Repeat the honest PPO labelling agent (variant watched_mem) with more random seeds, for kappa 2 and 5.

    python scripts/ppo_after_seeds.py [--workers 8]

Same data, state, reward and tests as scripts/ppo_after.py (seed 0). UAH: every driver held out in turn.
Outputs data/ppo_after_seeds.csv (one row per kappa, seed and test)
"""
import argparse
import os
import pickle
import sys
import tempfile
import warnings
from multiprocessing import get_context

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ppo_after as pa  # noqa: E402


def fit(args):
    name, path, kappa, seed, steps = args
    warnings.simplefilter("ignore")
    pa.VARIANT, pa.KAPPA = "watched_mem", kappa
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(1)
    with open(path, "rb") as f:
        tr = pickle.load(f)[name]
    m = PPO("MlpPolicy", pa.AfterEnv(tr, pa.CLASSES), seed=seed, verbose=0, ent_coef=0.01, n_steps=4096,
            batch_size=512, gamma=1.0)
    with torch.no_grad():
        m.policy.action_net.bias[0] += 4.0
    m.learn(total_timesteps=steps)
    out = os.path.join(pa.DATA_DIR, f"ppo_after_{name}_watched_mem_k{kappa:g}_s{seed}.zip")
    m.save(out)
    return (name, kappa, seed), out


def test(args):
    (kappa, seed), models, uah_path, ger_path = args
    warnings.simplefilter("ignore")
    pa.VARIANT, pa.KAPPA = "watched_mem", kappa
    from stable_baselines3 import PPO
    seqs = pickle.load(open(uah_path, "rb"))["all"]
    rows = []
    u = pd.concat([pa.label_all(PPO.load(models[f"lodo_{d}"]), [p for s in seqs if s["group"] == d for p in pa.pieces(s)])
                   for d in sorted({s["group"] for s in seqs})])
    rows.append({"test": "UAH", **pa.acc(u), "first_second_share": u["first_second_label"].mean()})
    m = PPO.load(models["all"])
    for name, te in pickle.load(open(ger_path, "rb")).items():
        df = pa.label_all(m, te)
        rows.append({"test": name, **pa.acc(df), "first_second_share": df["first_second_label"].mean()})
    return [{"kappa": kappa, "seed": seed, **r} for r in rows]


def main(workers, steps):
    pa.VARIANT = "watched_mem"
    seqs = pa.load_uah()
    data = {f"lodo_{d}": [s for s in seqs if s["group"] != d] for d in sorted({s["group"] for s in seqs})}
    data["all"] = seqs
    tmp = tempfile.mkdtemp()
    up, gp = os.path.join(tmp, "u.pkl"), os.path.join(tmp, "g.pkl")
    pickle.dump(data, open(up, "wb"))
    pickle.dump(pa.load_german(), open(gp, "wb"))
    runs = [(k, s) for k in (2.0, 5.0) for s in (1, 2)]
    with get_context("spawn").Pool(workers) as pool:
        done = dict(pool.map(fit, [(n, up, k, s, steps) for k, s in runs for n in data], chunksize=1))
        res = pool.map(test, [((k, s), {n: done[(n, k, s)] for n in data}, up, gp) for k, s in runs], chunksize=1)
    out = pd.DataFrame([r for x in res for r in x])
    out.to_csv(os.path.join(pa.DATA_DIR, "ppo_after_seeds.csv"), index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--steps", type=int, default=1_000_000)
    a = p.parse_args()
    main(a.workers, a.steps)
