"""
One labeling agent with tunable knobs instead of one retraining per setting (Dr. Daher, 11 Nov 2026), trained on the
US calibrated SUMO roads only and tested on the simulated German autobahn (env/knob_ref.py).

    python scripts/knob_agent.py [--steps 2000000] [--workers 5]

Training (PPO, wait 1 s / 5 s, inputs of the relative agent B of scripts/german_transfer.py, planted seeds 0 to 6 of
the other roads; data/clean/planted.csv.gz):
  conditioned seed 0, seed 1   knobs drawn at random every episode, knob values in the state
  fixed wait 0.008             plain agent retrained at wait_cost 0.008 (other knobs default)
  fixed miss 4                 plain agent retrained at miss 4
  fixed default                data/german_B_relative.zip (same setting, trained before)
Tests (seeds 7 to 9, cars with at least 60 s): autobahn (data/clean/planted_de.csv.gz) and the other roads.
1. default setting: conditioned against fixed default
2. retraining check: conditioned turned to wait 0.008 / miss 4 against the agents retrained there
3. sweeps without retraining (conditioned seed 0, autobahn test): wait cost, miss, danger, speed_x, lane_x
4. tuning for the autobahn without retraining: speed_x x lane_x grid scored on autobahn seeds 0 to 6 (tuning set),
   best setting tested on seeds 7 to 9
Metrics: balanced accuracy, accuracy per class, mean seconds to decide, dangerous aggressive drivers (highest danger
>= 0.5 within the first 60 s): share caught and seconds to flag them.
Outputs data/knob_agent.csv, data/knob_agent_*.zip
"""
import argparse
import itertools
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
from env.knob_ref import DEFAULT, KnobEnv  # noqa: E402
from env.labeling_ref import EXT_FEATURES, evaluate, run_policy, sequences_from_clean  # noqa: E402
from state_reward_ablation import CLASSES, STATES, TEST_SEEDS  # noqa: E402

CLEAN = os.path.join(DATA_DIR, "clean")
FEATS = STATES["small6"] + EXT_FEATURES
DANGER_MIN = 0.5


def load():
    other = sequences_from_clean(pd.read_csv(os.path.join(CLEAN, "planted.csv.gz")), extended=True)
    de = [s for s in sequences_from_clean(pd.read_csv(os.path.join(CLEAN, "planted_de.csv.gz")), extended=True)
          if s["label"] in CLASSES]
    train = [s for s in other if s["group"] not in TEST_SEEDS]
    tests = {"autobahn": [s for s in de if s["group"] in TEST_SEEDS and len(s["terms"]) >= 60],
             "other roads": [s for s in other if s["group"] in TEST_SEEDS and len(s["terms"]) >= 60]}
    rng = np.random.default_rng(0)
    tune = [s for s in de if s["group"] not in TEST_SEEDS and len(s["terms"]) >= 60]
    tests["autobahn tuning"] = [tune[i] for i in rng.permutation(len(tune))[:1500]]
    return train, tests


def train_job(args):
    name, knobs, conditioned, seed, steps, path = args
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(1)
    with open(path, "rb") as f:
        train, _ = pickle.load(f)
    env = KnobEnv(train, CLASSES, FEATS, knobs=knobs, conditioned=conditioned, wait5=True)
    m = PPO("MlpPolicy", env, seed=seed, verbose=0, ent_coef=0.01, n_steps=4096, batch_size=512, gamma=1.0)
    with torch.no_grad():
        m.policy.action_net.bias[0] += 4.0
    m.learn(total_timesteps=steps)
    out = os.path.join(DATA_DIR, f"knob_agent_{name.replace(' ', '_')}.zip")
    m.save(out)
    print("trained", name, flush=True)
    return name, out


def score(model, seqs, knobs, conditioned=True):
    env = KnobEnv(seqs, CLASSES, FEATS, knobs=knobs, conditioned=conditioned, wait5=True)
    preds, secs = run_policy(model, env, len(seqs))
    _, m = evaluate(seqs, preds, secs)
    dang = [i for i, s in enumerate(seqs) if s["label"] == "aggressive" and np.max(s["ext"][:60, 3]) >= DANGER_MIN]
    m["dangerous_caught"] = float(np.mean([preds[i] == "aggressive" for i in dang])) if dang else np.nan
    m["dangerous_seconds"] = float(np.mean([secs[i] for i in dang])) if dang else np.nan
    m["dangerous_n"] = len(dang)
    return m


def main(steps, workers):
    from stable_baselines3 import PPO
    train, tests = load()
    if steps < 100_000:                                   # smoke test: small test sets
        tests = {k: v[:40] for k, v in tests.items()}
    print({k: len(v) for k, v in tests.items()}, "train", len(train), flush=True)
    path = os.path.join(tempfile.mkdtemp(), "data.pkl")
    with open(path, "wb") as f:
        pickle.dump((train, tests), f)
    jobs = [("conditioned seed 0", None, True, 0, steps, path), ("conditioned seed 1", None, True, 1, steps, path),
            ("fixed wait 0.008", {"wait_cost": 0.008}, False, 0, steps // 2, path),
            ("fixed miss 4", {"miss": 4.0}, False, 0, steps // 2, path)]
    with get_context("spawn").Pool(min(workers, len(jobs))) as pool:
        models = {n: PPO.load(p) for n, p in pool.map(train_job, jobs)}
    models["fixed default"] = PPO.load(os.path.join(DATA_DIR, "german_B_relative.zip"))
    rows = []

    def add(part, agent, knobs, test, conditioned=True):
        m = score(models[agent], tests[test], knobs, conditioned)
        rows.append({"part": part, "agent": agent, "test": test, **{f"knob_{k}": v for k, v in {**DEFAULT, **knobs}.items()},
                     **m})
        print(part, agent, test, knobs, round(m["balanced_acc"], 3), round(m["seconds"], 1), flush=True)
        return m

    for test in ("autobahn", "other roads"):                                         # 1. default
        for agent in ("fixed default", "conditioned seed 0", "conditioned seed 1"):
            add("1 default", agent, {}, test, agent.startswith("conditioned"))
    for knobs, fixed in (({"wait_cost": 0.008}, "fixed wait 0.008"), ({"miss": 4.0}, "fixed miss 4")):  # 2. retrain check
        for test in ("autobahn", "other roads"):
            add("2 retrain check", fixed, knobs, test, False)
            for agent in ("conditioned seed 0", "conditioned seed 1"):
                add("2 retrain check", agent, knobs, test)
    sweeps = {"wait_cost": [0.0005, 0.001, 0.002, 0.004, 0.008], "miss": [0.0, 1.0, 2.0, 3.0, 4.0],
              "danger": [0.0, 2.5, 5.0, 7.5, 10.0], "speed_x": [0.25, 0.5, 1.0, 2.0, 4.0], "lane_x": [0.25, 0.5, 1.0, 2.0, 4.0]}
    for k, vals in sweeps.items():                                                   # 3. sweeps
        for v in vals:
            add(f"3 sweep {k}", "conditioned seed 0", {k: v}, "autobahn")
    grid = [0.25, 0.5, 1.0, 2.0, 4.0]                                                # 4. autobahn tuning
    tune = []
    for sx, lx in itertools.product(grid, grid):
        m = add("4 tuning", "conditioned seed 0", {"speed_x": sx, "lane_x": lx}, "autobahn tuning")
        tune.append((m["balanced_acc"], sx, lx))
    _, sx, lx = max(tune)
    for agent in ("conditioned seed 0", "conditioned seed 1"):
        add("4 tuned on autobahn seeds 0 to 6", agent, {"speed_x": sx, "lane_x": lx}, "autobahn")
        add("4 tuned on autobahn seeds 0 to 6", agent, {"speed_x": sx, "lane_x": lx}, "other roads")
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(DATA_DIR, "knob_agent.csv" if steps >= 100_000 else "knob_agent_smoke.csv"), index=False)
    print(out[["part", "agent", "test", "knob_wait_cost", "knob_miss", "knob_danger", "knob_speed_x", "knob_lane_x",
               "balanced_acc", "acc_aggressive", "acc_normal", "seconds", "dangerous_caught", "dangerous_seconds"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=2_000_000)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    main(a.steps, a.workers)
