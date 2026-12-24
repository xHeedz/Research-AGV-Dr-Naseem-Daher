"""
One model, one dataset, one change at a time: the labeling agent (PPO, wait 1 s / wait 5 s / three labels, risk reward) on
the planted SUMO test drivers (seeds 7 to 9), trained on seeds 0 to 6, with the new signals, the FSM experts and the
KAN shapes added step by step.

    python scripts/integrated_ladder.py [--steps 1000000] [--seeds 0 1 2] [--workers 4]

  base                8 inputs
  signals             + the 5 new signal inputs
  signals + KAN       + KAN shapes in the score: speed cubed, acceleration straight, weights of data/kan_shapes_weights.json
  signals + FSM       + one expert per road type (no road type input), each test car goes to the expert of its road type
  signals + FSM + KAN all of them
An expert gets the same number of steps as a joint agent, so the FSM rows use 3x the training in total.
Outputs data/integrated_ladder.csv (per config, seed, road type)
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
from env.labeling_ref import LabelingRefEnv, run_policy, sequences_from_clean  # noqa: E402

ENVS = ("highway", "urban", "weather")


def kan_terms(s):
    """same sequence with the KAN shapes: speed term cubed, acceleration term (|a| / 5)^2 back to |a| / 5"""
    t = s["terms"].copy()
    t[:, 0] = t[:, 0] ** 3
    t[:, 1] = np.sqrt(t[:, 1])
    return {**s, "terms": t}


def job(args):
    config, env_only, seed, path, steps = args
    import torch
    from fsm_vs_joint import EXPERT, JOINT
    from model.aggressiveness_model import REF_WEIGHTS
    from state_reward_ablation import CLASSES, STATES, train_agent
    torch.set_num_threads(1)
    with open(path, "rb") as f:
        train, test = pickle.load(f)
    weights = REF_WEIGHTS
    if "KAN" in config:
        w = json.load(open(os.path.join(DATA_DIR, "kan_shapes_weights.json")))["weights"]["KAN shapes (both)"]
        weights = np.asarray(w, float)
        train, test = [kan_terms(s) for s in train], [kan_terms(s) for s in test]
    feats = STATES["small6"] if config == "base" else (EXPERT if env_only else JOINT)
    if env_only:
        train = [s for s in train if s["environment"] == env_only]
        test = [s for s in test if s["environment"] == env_only]
    cfg = dict(features=feats, wait5=True, risk=True, weights=weights)
    model = train_agent("ppo", LabelingRefEnv(train, CLASSES, **cfg), steps, seed)
    preds, secs = run_policy(model, LabelingRefEnv(test, CLASSES, **cfg), len(test))
    print(config, env_only, seed, flush=True)
    return pd.DataFrame({"config": config, "seed": seed, "true": [s["label"] for s in test], "pred": preds, "seconds": secs,
                         "environment": [s["environment"] for s in test]})


def balanced(e):
    return float((e["true"] == e["pred"]).groupby(e["true"]).mean().mean())


def main(steps, seeds, workers):
    from state_reward_ablation import TEST_SEEDS
    seqs = sequences_from_clean(pd.read_csv(os.path.join(DATA_DIR, "clean", "planted.csv.gz")), extended=True)
    train = [s for s in seqs if s["group"] not in TEST_SEEDS]
    test = [s for s in seqs if s["group"] in TEST_SEEDS and len(s["terms"]) >= 60]
    path = os.path.join(tempfile.mkdtemp(), "seqs.pkl")
    with open(path, "wb") as f:
        pickle.dump((train, test), f)
    jobs = []
    for sd in seeds:
        jobs += [(c, None, sd, path, steps) for c in ("base", "signals", "signals + KAN")]
        jobs += [(c, e, sd, path, steps) for c in ("signals + FSM", "signals + FSM + KAN") for e in ENVS]
    with get_context("spawn").Pool(workers) as pool:
        ep = pd.concat(pool.imap_unordered(job, jobs), ignore_index=True)
    rows = []
    for (c, sd), g in ep.groupby(["config", "seed"]):
        rows.append({"config": c, "seed": sd, "environment": "all", "balanced_acc": balanced(g), "seconds": g["seconds"].mean()})
        for env, h in g.groupby("environment"):
            rows.append({"config": c, "seed": sd, "environment": env, "balanced_acc": balanced(h), "seconds": h["seconds"].mean()})
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(DATA_DIR, "integrated_ladder.csv"), index=False)
    print(r.groupby(["config", "environment"])["balanced_acc"].agg(["mean", "std"]).round(3).unstack("environment").to_string())
    print(r[r.environment == "all"].groupby("config")["seconds"].mean().round(1).to_string())


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    main(a.steps, a.seeds, a.workers)
