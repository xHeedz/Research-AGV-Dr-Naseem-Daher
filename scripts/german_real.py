"""
The Gaussian agent on the real German drone datasets (highD, exiD, inD, rounD, uniD). They carry no driver labels, so
the test is a prediction: from the first half of a car's track, will it break a rule in the second half?

    python scripts/german_real.py [--steps 1000000] [--seeds 0 1] [--workers 4] [--max-cars 30000]

Rule broken in a second: time headway under 0.9 s, or 20% or more over the speed limit (unknown limit: not broken).
Input: first half of the track only. Truth z: share of the second half seconds with a rule broken; a car counts as a
violator when z >= 0.5. Tracks of at least 10 s. Every third recording of each dataset is held out for the test.
Models (PPO Gaussian, env/gaussian_ref.py, extended state):
  simulator only    trained on the continuous SUMO drivers (true aggressiveness), never saw real German data
  all German        trained on the training recordings of the five datasets, truth = z above
  this dataset      trained only on the training recordings of the dataset it is tested on
Baselines: persistence (share of first half seconds with a rule broken), reference formula on the first half.
Metrics per test dataset: AUC for violators, Spearman with z, and for the models trained on z the share of cars inside
the 90% band. Persistence is the check that matters: the rule is also visible in the first half.
Outputs data/german_real.csv (per model, seed, dataset), data/german_real_data.csv (cars, violators per dataset)
"""
import argparse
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
from env.labeling_ref import sequences_from_clean, state_vector  # noqa: E402
from model.aggressiveness_model import reference_score  # noqa: E402

DATASETS = {"highD": "highd", "exiD": "exid", "inD": "ind", "rounD": "round", "uniD": "unid"}
HEADWAY_S, OVER_LIMIT, VIOLATOR = 0.9, 0.2, 0.5
HORIZON = 60
Z90 = 1.645


def features():
    from fsm_vs_joint import JOINT
    return JOINT


def rule_broken(s):
    """per second, from the fields of a sequence (extended=True): ext column 1 = speed vs limit"""
    v = s["speed_kmh"] / 3.6
    with np.errstate(invalid="ignore", divide="ignore"):
        thw = np.where(s["gap_m"] > 0, s["gap_m"] / np.maximum(v, 0.5), np.inf)
        return (thw < HEADWAY_S) | (s["ext"][:, 1] >= OVER_LIMIT)


def split_track(s):
    """sequence -> same sequence cut to its first half, with z (second half share) and past (first half share)"""
    broken = rule_broken(s)
    h = len(broken) // 2
    out = dict(s)
    for k in ("terms", "leader", "speed_kmh", "gap_m", "ext"):
        out[k] = s[k][:h]
    out["z"], out["past"] = float(broken[h:].mean()), float(broken[:h].mean())
    return out


def rank_auc(score, y):
    y = np.asarray(y, bool)
    if y.sum() == 0 or (~y).sum() == 0:
        return np.nan
    r = pd.Series(np.asarray(score, float)).rank().to_numpy()
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def spearman(a, b):
    return float(pd.Series(a).rank().corr(pd.Series(b).rank()))


def final_obs(seqs):
    feats = features()
    return np.array([state_vector(s["terms"], s["leader"], min(len(s["terms"]), HORIZON), HORIZON, s["environment"], feats,
                                  ext=s["ext"], country=s.get("country")) for s in seqs], dtype=np.float32)


def prepare(max_cars):
    rng = np.random.default_rng(0)
    train, test, info = {}, {}, []
    for name, file in DATASETS.items():
        d = pd.read_csv(os.path.join(DATA_DIR, "clean", f"{file}.csv.gz"))
        seqs = [split_track(s) for s in sequences_from_clean(d, extended=True)]
        seqs = [s for s in seqs if len(s["terms"]) >= 5]
        if len(seqs) > max_cars:
            seqs = [seqs[i] for i in rng.permutation(len(seqs))[:max_cars]]
        recs = sorted({str(s["group"]) for s in seqs})
        held = set(recs[::3])
        train[name] = [s for s in seqs if str(s["group"]) not in held]
        test[name] = [s for s in seqs if str(s["group"]) in held]
        info.append({"dataset": name, "cars": len(seqs), "recordings": len(recs), "test_cars": len(test[name]),
                     "violators_test": int(sum(s["z"] >= VIOLATOR for s in test[name])),
                     "violator_share": float(np.mean([s["z"] >= VIOLATOR for s in seqs])),
                     "median_input_s": float(np.median([len(s["terms"]) for s in seqs]))})
        print(info[-1], flush=True)
    return train, test, info


def job(args):
    """one training; returns one row per test dataset"""
    name, seed, path, steps = args
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(1)
    with open(path, "rb") as f:
        train, test = pickle.load(f)
    if name == "simulator only":
        from gaussian_agent import TEST_SEEDS, load
        tr = [s for s in load() if s["group"] not in TEST_SEEDS]
    elif name == "all German":
        tr = [s for v in train.values() for s in v]
    else:
        tr = train[name]
    model = PPO("MlpPolicy", GaussianEnv(tr, features(), HORIZON), seed=seed, verbose=0, gamma=0.0, n_steps=4096,
                batch_size=512, ent_coef=0.0)
    model.learn(total_timesteps=steps)
    rows = []
    for ds, te in test.items():
        if name in DATASETS and ds != name:
            continue
        a, _ = model.predict(final_obs(te), deterministic=True)
        mu, sd = decode(a)
        z = np.array([s["z"] for s in te])
        rows.append({"model": "this dataset" if name in DATASETS else name, "seed": seed, "dataset": ds,
                     "auc": rank_auc(mu, z >= VIOLATOR), "spearman": spearman(mu, z),
                     "coverage90": np.nan if name == "simulator only" else float((np.abs(z - mu) <= Z90 * sd).mean()),
                     "mean_sigma": float(sd.mean())})
    print(name, seed, [round(r["auc"], 3) for r in rows], flush=True)
    return rows


def baselines(test):
    rows = []
    for ds, te in test.items():
        z = np.array([s["z"] for s in te])
        past = np.array([s["past"] for s in te])
        form = np.array([float(reference_score(np.nanmean(s["terms"], axis=0))) for s in te])
        rows.append({"model": "persistence", "seed": 0, "dataset": ds, "auc": rank_auc(past, z >= VIOLATOR),
                     "spearman": spearman(past, z)})
        rows.append({"model": "formula", "seed": 0, "dataset": ds, "auc": rank_auc(np.nan_to_num(form), z >= VIOLATOR),
                     "spearman": spearman(np.nan_to_num(form), z)})
    return rows


def main(steps, seeds, workers, max_cars):
    train, test, info = prepare(max_cars)
    pd.DataFrame(info).to_csv(os.path.join(DATA_DIR, "german_real_data.csv"), index=False)
    rows = baselines(test)
    path = os.path.join(tempfile.mkdtemp(), "seqs.pkl")
    with open(path, "wb") as f:
        pickle.dump((train, test), f)
    jobs = [(n, sd, path, steps) for sd in seeds for n in ["simulator only", "all German"] + list(DATASETS)]
    with get_context("spawn").Pool(workers) as pool:
        for r in pool.imap_unordered(job, jobs):
            rows += r
            pd.DataFrame(rows).sort_values(["model", "seed", "dataset"]).to_csv(os.path.join(DATA_DIR, "german_real.csv"), index=False)   # jobs finish in any order
    res = pd.DataFrame(rows)
    with pd.option_context("display.width", 200):
        print(res.groupby(["dataset", "model"])[["auc", "spearman", "coverage90", "mean_sigma"]].mean().round(3).to_string())


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-cars", type=int, default=30000)
    a = p.parse_args()
    main(a.steps, a.seeds, a.workers, a.max_cars)
