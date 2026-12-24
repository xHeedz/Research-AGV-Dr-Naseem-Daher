"""
The full model on the real German test of scripts/german_real.py (same cars, same truth): Gaussian agents trained only on
the continuous SUMO drivers, with the new signals, the FSM experts (highway expert for highD and exiD, urban expert for
inD, rounD and uniD) and optionally the KAN shapes.

    python scripts/german_real_fsm.py [--steps 1000000] [--seeds 0 1] [--workers 4]

Outputs data/german_real_fsm.csv (per model, seed, dataset)
"""
import argparse
import json
import os
import pickle
import sys
import tempfile
import warnings
from multiprocessing import get_context

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA_DIR  # noqa: E402
from env.gaussian_ref import GaussianEnv, decode  # noqa: E402
from env.labeling_ref import state_vector  # noqa: E402
from german_real import HORIZON, VIOLATOR, prepare, rank_auc, spearman  # noqa: E402
from integrated_ladder import kan_terms  # noqa: E402
from model.aggressiveness_model import REF_WEIGHTS  # noqa: E402

ROAD = {"highD": "highway", "exiD": "highway", "inD": "urban", "rounD": "urban", "uniD": "urban"}


def job(args):
    config, road, seed, path, steps = args
    import torch
    from stable_baselines3 import PPO
    from fsm_vs_joint import EXPERT
    from gaussian_agent import TEST_SEEDS, load
    torch.set_num_threads(1)
    with open(path, "rb") as f:
        test = pickle.load(f)
    tr = [s for s in load() if s["group"] not in TEST_SEEDS and s["environment"] == road]
    weights = REF_WEIGHTS
    if "KAN" in config:
        weights = np.asarray(json.load(open(os.path.join(DATA_DIR, "kan_shapes_weights.json")))["weights"]["KAN shapes (both)"], float)
        tr = [kan_terms(s) for s in tr]
    model = PPO("MlpPolicy", GaussianEnv(tr, EXPERT, HORIZON, weights=weights), seed=seed, verbose=0, gamma=0.0, n_steps=4096,
                batch_size=512, ent_coef=0.0)
    model.learn(total_timesteps=steps)
    rows = []
    for ds, te in test.items():
        if ROAD[ds] != road:
            continue
        cars = [kan_terms(s) for s in te] if "KAN" in config else te
        X = np.array([state_vector(s["terms"], s["leader"], min(len(s["terms"]), HORIZON), HORIZON, s["environment"], EXPERT,
                                   weights=weights, ext=s["ext"]) for s in cars], dtype=np.float32)
        a, _ = model.predict(X, deterministic=True)
        mu, _ = decode(a)
        z = np.array([s["z"] for s in te])
        rows.append({"model": config, "seed": seed, "dataset": ds, "auc": rank_auc(mu, z >= VIOLATOR), "spearman": spearman(mu, z)})
    print(config, road, seed, [round(r["auc"], 3) for r in rows], flush=True)
    return rows


def main(steps, seeds, workers):
    _, test, _ = prepare(30000)
    path = os.path.join(tempfile.mkdtemp(), "test.pkl")
    with open(path, "wb") as f:
        pickle.dump(test, f)
    jobs = [(c, r, sd, path, steps) for sd in seeds for c in ("signals + FSM", "signals + FSM + KAN") for r in ("highway", "urban")]
    rows = []
    with get_context("spawn").Pool(workers) as pool:
        for r in pool.imap_unordered(job, jobs):
            rows += r
            pd.DataFrame(rows).sort_values(["model", "seed", "dataset"]).to_csv(os.path.join(DATA_DIR, "german_real_fsm.csv"), index=False)   # jobs finish in any order
    res = pd.DataFrame(rows)
    print(res.groupby(["model", "dataset"])["auc"].mean().unstack().round(3)[list(ROAD)].to_string())


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    main(a.steps, a.seeds, a.workers)
