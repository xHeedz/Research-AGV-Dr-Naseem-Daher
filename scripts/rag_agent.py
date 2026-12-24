"""
RAG context in the agent state: before deciding, the agent is told how its driver ranks among normal drivers retrieved
from the same situation (road type and density = SUMO scenario, traffic state = median speed of the surrounding cars
relative to the limit: congested / dense / free). Retrieval is an exact match on that context key (the context fields
of model/rag.py), over the normal training drivers (seeds 0 to 6).

    python scripts/rag_agent.py [--steps 1000000] [--seeds 0 1 2]

ctx_pct (env/labeling_ref.py) = share of retrieved normal drivers whose score so far, after the same number of seconds,
is below this driver's: 0.5 = typical for this situation, near 1 = higher than almost every normal driver here.
Agents: joint_risk of scripts/fsm_vs_joint.py (extended state, risk reward) with and without ctx_pct, PPO, each seed.
Test: seeds 7 to 9 (references built from training drivers only).
Outputs data/rag_agent.csv (per agent, seed, road type), data/rag_contexts.csv (drivers retrieved per context)
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA_DIR  # noqa: E402
from env.labeling_ref import CONTEXT_FEATURES, LabelingRefEnv, run_policy, sequences_from_clean  # noqa: E402
from fsm_vs_joint import JOINT, metrics  # noqa: E402
from model.aggressiveness_model import REF_WEIGHTS  # noqa: E402
from state_reward_ablation import CLASSES, TEST_SEEDS, train_agent  # noqa: E402

HORIZON = 60
TRAFFIC_BINS = (0.6, 0.85)                  # median traffic speed / limit: congested below 0.6, free above 0.85


def running_scores(terms, horizon=HORIZON):
    """score_run (0 to 1) after 1..horizon seconds, unknown terms left out, as in env/labeling_ref.state_vector"""
    x = terms[:horizon]
    k = ~np.isnan(x)
    cs, cn = np.cumsum(np.where(k, x, 0.0), axis=0), np.cumsum(k, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        run = cs / cn
    w = np.asarray(REF_WEIGHTS, float)
    known = ~np.isnan(run)
    num = (np.where(known, run, 0.0) * w).sum(axis=1)
    den = (known * w).sum(axis=1)
    return np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)


def context_keys(d):
    """vid -> context key (scenario | traffic state)"""
    g = d.groupby("vid")
    rel = g["traffic_kmh"].median() / g["speed_limit_kmh"].median()
    state = np.where(rel.isna(), "unknown", np.where(rel < TRAFFIC_BINS[0], "congested",
                                                     np.where(rel < TRAFFIC_BINS[1], "dense", "free")))
    scen = g["scenario"].first()
    return {v: f"{s} | {t}" for v, s, t in zip(rel.index, scen[rel.index], state)}


def build_reference(train, offsets=(0, 20, 40)):
    """context key -> (horizon, K) sorted running scores of the normal training drivers (several start offsets each)"""
    by = {}
    for s in train:
        if s["label"] != "normal":
            continue
        for o in offsets:
            if len(s["terms"]) - o >= HORIZON:
                by.setdefault(s["ctx"], []).append(running_scores(s["terms"][o:]))
    return {k: np.sort(np.array(v).T, axis=1) for k, v in by.items() if len(v) >= 20}


def main(steps, seeds):
    d = pd.read_csv(os.path.join(DATA_DIR, "clean", "planted.csv.gz"))
    keys = context_keys(d)
    seqs = sequences_from_clean(d, extended=True)
    for s in seqs:
        s["ctx"] = keys.get(s["trip"], "unknown")
    train = [s for s in seqs if s["group"] not in TEST_SEEDS]
    test = [s for s in seqs if s["group"] in TEST_SEEDS and len(s["terms"]) >= 60]
    ref = build_reference(train)
    for s in seqs:
        s["ctx_ref"] = ref.get(s["ctx"])
    pd.DataFrame([{"context": k, "normal_reference_runs": v.shape[1],
                   "test_drivers": sum(s["ctx"] == k for s in test)} for k, v in sorted(ref.items())]).to_csv(
        os.path.join(DATA_DIR, "rag_contexts.csv"), index=False)
    print(f"{len(ref)} contexts; test drivers with a reference: "
          f"{np.mean([s['ctx_ref'] is not None for s in test]):.1%}", flush=True)
    out = os.path.join(DATA_DIR, "rag_agent.csv")
    rows = pd.read_csv(out).to_dict("records") if os.path.exists(out) else []
    done = {(r["agent"], r["seed"]) for r in rows}
    for seed in seeds:
        for name, feats in (("joint_risk", JOINT), ("joint_risk + RAG context", JOINT + CONTEXT_FEATURES)):
            if (name, seed) in done:
                continue
            t = time.time()
            cfg = dict(features=feats, wait5=True, risk=True)
            model = train_agent("ppo", LabelingRefEnv(train, CLASSES, **cfg), steps, seed)
            preds, secs = run_policy(model, LabelingRefEnv(test, CLASSES, **cfg), len(test))
            e = pd.DataFrame({"true": [s["label"] for s in test], "pred": preds, "seconds": secs,
                              "environment": [s["environment"] for s in test],
                              "max_danger": [float(np.max(s["ext"][:60, 3])) for s in test]})
            rows.append({"agent": name, "seed": seed, "environment": "all", **metrics(e)})
            for env, g in e.groupby("environment"):
                rows.append({"agent": name, "seed": seed, "environment": env, **metrics(g)})
            pd.DataFrame(rows).to_csv(out, index=False)
            print(f"{name} seed {seed}: balanced {rows[-4]['balanced_acc']:.3f} ({time.time() - t:.0f} s)", flush=True)
    r = pd.DataFrame(rows)
    print(r.groupby(["agent", "environment"])["balanced_acc"].agg(["mean", "std", "count"]).round(3).to_string())


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = p.parse_args()
    main(a.steps, a.seeds)
