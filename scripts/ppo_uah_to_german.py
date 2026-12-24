"""
PPO labeling agent trained on the labelled UAH drivers, then run on German cars: per car, the true label next to the
agent's label, and the accuracy on UAH (drivers held out) against the accuracy on each German data set.

    python scripts/ppo_uah_to_german.py [--steps 1000000] [--workers 4]

Agent: env/labeling_ref.py, classes normal / aggressive (UAH has no conservative label), 8 inputs ("small6"), wait
1 s / 5 s, horizon 60 s, PPO. UAH: normal and aggressive trips; every driver held out in turn (6 trainings), tested on
the held out driver's trips cut into 60 s pieces (each piece carries the trip label). A 7th agent trained on all six
drivers is run on Germany.
German ground truth (no driver labels exist): a car is "aggressive" when it breaks a rule in at least half of the
seconds the agent watches (first 60 s of its track): headway under 0.9 s, or 20% or more over the speed limit (no
limit: headway only). Otherwise "normal". Every third recording held out as in scripts/german_real.py; tracks of at
least 10 s.
If the agent still wants to wait at the last second of a track, its most likely label is taken.
Outputs data/ppo_uah_to_german_cars.csv (one row per car), data/ppo_uah_to_german.csv (accuracy per test set)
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
from env.labeling_ref import LabelingRefEnv, sequences_from_clean  # noqa: E402
from state_reward_ablation import STATES  # noqa: E402

CLEAN = os.path.join(DATA_DIR, "clean")
CLASSES = ("normal", "aggressive")
FEATS = STATES["small6"]
HORIZON, HEADWAY_S, OVER = 60, 0.9, 0.2
GERMAN = {"highD": "highd", "exiD": "exid", "inD": "ind", "rounD": "round", "uniD": "unid"}


def uah():
    seqs = [s for s in sequences_from_clean(pd.read_csv(os.path.join(CLEAN, "uah.csv.gz"))) if s["label"] in CLASSES]
    return seqs


def pieces(seq):
    """trip -> 60 s pieces, each with the trip label"""
    out = []
    T = len(seq["terms"])
    for a in range(0, T - 30 + 1, HORIZON):
        p = dict(seq)
        for k in ("terms", "leader", "speed_kmh", "gap_m"):
            p[k] = seq[k][a:a + HORIZON]
        p["trip"] = f"{seq['trip']}@{a}"
        out.append(p)
    return out


def german():
    out = {}
    for name, f in GERMAN.items():
        d = pd.read_csv(os.path.join(CLEAN, f"{f}.csv.gz"))
        lim = d["speed_limit_kmh"].to_numpy(float)
        v = d["speed_kmh"].to_numpy(float) / 3.6
        with np.errstate(invalid="ignore", divide="ignore"):
            thw = np.where(d["gap_m"] > 0, d["gap_m"] / np.maximum(v, 0.5), np.inf)
            over = np.where(lim > 0, d["speed_kmh"] >= (1 + OVER) * lim, False)
        d["broken"] = (thw < HEADWAY_S) | over
        seqs = sequences_from_clean(d)
        br = d[d["speed_kmh"] >= 5].sort_values(["vid", "t"]).groupby("vid")["broken"].apply(lambda x: x.to_numpy())
        recs = sorted({str(s["group"]) for s in seqs})
        held = set(recs[::3])
        test = []
        for s in seqs:
            if str(s["group"]) not in held or len(s["terms"]) < 10:
                continue
            b = br.get(s["trip"], br.get(int(s["trip"]) if str(s["trip"]).isdigit() else s["trip"]))
            if b is None:
                continue
            n = min(HORIZON, len(s["terms"]))
            s = dict(s)
            s["rule_share"] = float(np.mean(b[:n]))
            s["label"] = "aggressive" if s["rule_share"] >= 0.5 else "normal"
            test.append(s)
        out[name] = test
        print(name, len(test), "test cars,", sum(s["label"] == "aggressive" for s in test), "aggressive", flush=True)
    return out


def train(args):
    name, path, steps, seed = args
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(1)
    with open(path, "rb") as f:
        tr = pickle.load(f)[name]
    env = LabelingRefEnv(tr, CLASSES, features=FEATS, horizon=HORIZON, wait5=True)
    m = PPO("MlpPolicy", env, seed=seed, verbose=0, ent_coef=0.01, n_steps=4096, batch_size=512, gamma=1.0)
    with torch.no_grad():
        m.policy.action_net.bias[0] += 4.0
    m.learn(total_timesteps=steps)
    out = os.path.join(DATA_DIR, f"ppo_uah_{name}.zip")
    m.save(out)
    print("trained", name, flush=True)
    return name, out


def label_all(model, seqs):
    """deterministic policy; at the last second a wait becomes the most likely label"""
    import torch
    env = LabelingRefEnv(seqs, CLASSES, features=FEATS, horizon=HORIZON, wait5=True)
    nw = len(env.waits)
    rows = []
    for i, s in enumerate(seqs):
        obs, _ = env.reset(options={"seq": i, "t0": 0})
        while True:
            a, _ = model.predict(obs, deterministic=True)
            a = int(a)
            if a < nw and env.n >= env.max_n:
                with torch.no_grad():
                    p = model.policy.get_distribution(model.policy.obs_to_tensor(obs)[0]).distribution.probs[0].numpy()
                a = nw + int(np.argmax(p[nw:]))
            obs, _, done, _, info = env.step(a)
            if done:
                break
        rows.append({"car": s["trip"], "true": s["label"], "ppo": info["predicted"], "seconds": info["seconds"],
                     "track_s": len(s["terms"]), "rule_share": s.get("rule_share", np.nan)})
    return pd.DataFrame(rows)


def acc(df):
    ok = df["true"] == df["ppo"]
    per = df.assign(ok=ok).groupby("true")["ok"].mean()
    return {"cars": len(df), "aggressive": int((df["true"] == "aggressive").sum()), "accuracy": float(ok.mean()),
            "balanced_accuracy": float(per.mean()), "aggressive_caught": float(per.get("aggressive", np.nan)),
            "normal_correct": float(per.get("normal", np.nan)), "seconds": float(df["seconds"].mean())}


def main(steps, workers):
    from stable_baselines3 import PPO
    seqs = uah()
    drivers = sorted({s["group"] for s in seqs})
    data = {f"lodo_{d}": [s for s in seqs if s["group"] != d] for d in drivers}
    data["all"] = seqs
    path = os.path.join(tempfile.mkdtemp(), "uah.pkl")
    with open(path, "wb") as f:
        pickle.dump(data, f)
    jobs = [(n, path, steps, 0) for n in data]
    with get_context("spawn").Pool(workers) as pool:
        models = dict(pool.map(train, jobs))
    cars, summary = [], []
    uah_rows = []
    for d in drivers:
        test = [p for s in seqs if s["group"] == d for p in pieces(s)]
        df = label_all(PPO.load(models[f"lodo_{d}"]), test).assign(test="UAH (driver held out)", driver=d)
        uah_rows.append(df)
    u = pd.concat(uah_rows)
    cars.append(u)
    summary.append({"test": "UAH (labelled, driver held out)", **acc(u)})
    print(summary[-1], flush=True)
    model = PPO.load(models["all"])
    for name, test in german().items():
        df = label_all(model, test).assign(test=name)
        cars.append(df)
        summary.append({"test": f"{name}, Germany (rule labels)", **acc(df)})
        print(summary[-1], flush=True)
    pd.concat(cars).to_csv(os.path.join(DATA_DIR, "ppo_uah_to_german_cars.csv"), index=False)
    out = pd.DataFrame(summary)
    out.to_csv(os.path.join(DATA_DIR, "ppo_uah_to_german.csv"), index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    main(a.steps, a.workers)
