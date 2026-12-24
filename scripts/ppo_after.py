"""
The PPO labeling agent after this week's changes, against the agent before (scripts/ppo_uah_to_german.py), same
training (UAH, every driver held out in turn) and same tests (UAH 60 s pieces, German cars with rule labels).

    python scripts/ppo_after.py [--steps 1000000] [--workers 4]

Changes:
  state   + KAN formula score of the seconds seen, + 5 min memory of the KAN score (from the start of the trip),
          + DriveSafe cues so far (share of time > 15% over the limit, share < 0.5 s headway, harsh brakes and harsh
          accelerations per minute), + speed against traffic and lane wobble so far
  reward  risk reward whose danger also counts the formula knobs:
          d_t = max[(1 - TTC/4)^2, (1 - tau/h0)^2, lambda_f x_flow, lambda_l x_lane], h0 = 1 s, lambda_f = 1,
          lambda_l = 0.5; each second watched -c_w (1 + kappa d_t), missed aggressive -(1 + mu max d_t)
Reward hacking fix (--variant, 30 Nov): with the danger above, lane wobble is almost never 0, so every waited second
is expensive and the agent learned to label after 1 s without watching. Variants:
  hacked      wait cost and miss penalty use the danger above (the run of 16 Nov)
  wait_phys   wait cost uses only physical danger (TTC, headway); the miss penalty keeps the full danger
  threshold   flow and wobble count only above 10% faster than traffic and 0.5 m off centre, in both terms
Outputs data/ppo_after[_<variant>].csv, data/ppo_after[_<variant>]_cars.csv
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
from ppo_uah_to_german import CLASSES, FEATS, GERMAN, HEADWAY_S, HORIZON, OVER, acc  # noqa: E402

CLEAN = os.path.join(DATA_DIR, "clean")
KAN_W = np.array([0.40, 0.10, 0.40, 0.10])
TAU_MEM = 300.0
H0, LAMBDA_F, LAMBDA_L = 1.0, 1.0, 0.5
VARIANT = "hacked"
COLS = {"hacked": (10, 10), "wait_phys": (11, 10), "threshold": (12, 12), "watched_mem": (11, 10), "kan_reward": (13, 13)}
KAPPA = 5.0
# kan_reward (final): as watched_mem, but the danger of a second is the KAN shaped score of that second
# (0.35 v^2 + 0.15 a + 0.40 g^2 + 0.10 l), counted above 0.2: d = clip((s - 0.2) / 0.4, 0, 1)
# watched_mem: as wait_phys, but the 5 min memory only covers the seconds the agent has watched (no trip history
# from before the start of the episode, which on UAH reveals the trip label)     # (wait cost column, miss column)
EXTRA = ["kan_run", "kan_mem", "o15_run", "h05_run", "brake_rate", "acc_rate", "flow_run", "lane_run"]


def per_second_extra(d):
    """columns needed by the new state and danger, aligned with sequences_from_clean (speed >= 5, sorted)"""
    d = d[d["speed_kmh"] >= 5.0].sort_values(["vid", "t"]).copy()
    from datasets.signals import add_signals
    from datasets.windows import per_second_terms
    d = add_signals(per_second_terms(d))
    v = d["speed_kmh"].to_numpy(float)
    gap = d["gap_m"].to_numpy(float)
    lim = d["speed_limit_kmh"].to_numpy(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        thw = np.where(gap > 0, gap / np.maximum(v / 3.6, 0.5), np.inf)
        close = np.where(thw < H0, (1 - thw / H0) ** 2, 0.0)
        ttc = np.nan_to_num(d["t_ttc"].to_numpy(float), nan=0.0)
        flow = np.nan_to_num(d["t_rel_traffic"].to_numpy(float), nan=0.0)
        lane = np.nan_to_num(d["t_wave"].to_numpy(float), nan=0.0)
        flow_t = np.clip((np.nan_to_num(d["rel_traffic"].to_numpy(float), nan=0.0) - 0.1) / 0.3, 0, 1)
        lane_t = np.clip((np.abs(np.nan_to_num(d["wave_m"].to_numpy(float), nan=0.0)) - 0.5) / 1.0, 0, 1)
        X = np.c_[np.minimum(v / 150, 1) ** 3, np.minimum(np.abs(d["accel"].to_numpy(float)) / 5, 1),
                  d["t_prox2"].to_numpy(float), d["t_wave"].to_numpy(float),
                  np.where(lim > 0, (v > 1.15 * lim).astype(float), np.nan), (thw < 0.5).astype(float),
                  (d["accel"].to_numpy(float) < -0.19 * 9.81).astype(float),
                  (d["accel"].to_numpy(float) > 0.12 * 9.81).astype(float), flow, lane,
                  np.maximum.reduce([ttc, close, LAMBDA_F * flow, LAMBDA_L * lane]),          # 10 full danger
                  np.maximum(ttc, close),                                                  # 11 physical only
                  np.maximum.reduce([ttc, close, LAMBDA_F * flow_t, LAMBDA_L * lane_t]),   # 12 thresholded
                  np.clip((np.nan_to_num(0.35 * np.minimum(v / 150, 1) ** 2
                                         + 0.15 * np.minimum(np.abs(d["accel"].to_numpy(float)) / 5, 1))
                           + np.nan_to_num(0.40 * d["t_prox2"].to_numpy(float))
                           + np.nan_to_num(0.10 * d["t_wave"].to_numpy(float)) - 0.2) / 0.4, 0, 1)]  # 13 KAN danger
    return d["vid"].astype(str).to_numpy(), X


def kan_score(T):
    k = ~np.isnan(T)
    den = (k * KAN_W).sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (np.where(k, T, 0) * KAN_W).sum(axis=-1) / den, 0.0)


def attach(seqs, vids, X):
    """add per second extra columns (x) and the memory score (mem) to each sequence"""
    starts = np.flatnonzero(np.r_[True, vids[1:] != vids[:-1]])
    ends = np.r_[starts[1:], len(vids)]
    by = {vids[a]: X[a:b] for a, b in zip(starts, ends)}
    out = []
    for s in seqs:
        x = by.get(str(s["trip"]))
        if x is None or len(x) != len(s["terms"]):
            continue
        T = x[:, :4]
        mem = np.zeros(len(T))
        num, den = np.zeros(4), np.zeros(4)
        decay = np.exp(-1.0 / TAU_MEM)
        for t in range(len(T)):
            k = ~np.isnan(T[t])
            num, den = num * decay + np.where(k, T[t], 0), den * decay + k
            m = np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)
            mem[t] = kan_score(m)
        s = dict(s)
        s["x"], s["mem"] = x, mem
        if "ext" in s:                                    # missed aggressive uses the new danger
            s["ext"] = s["ext"].copy()
            s["ext"][:, 3] = x[:, COLS[VARIANT][1]]
        out.append(s)
    return out


class AfterEnv(LabelingRefEnv):
    def __init__(self, sequences, classes, **kw):
        super().__init__(sequences, classes, features=FEATS, horizon=HORIZON, wait5=True, risk=True, **kw)
        self.kappa = KAPPA
        from gymnasium import spaces
        self.observation_space = spaces.Box(-2.0, 2.0, shape=(len(FEATS) + len(EXTRA),), dtype=np.float32)

    def _obs(self):
        o = super()._obs()
        s = self.sequences[self.i]
        x = s["x"][self.t0:self.t0 + self.n]
        mins = max(self.n / 60.0, 1 / 60.0)
        mem = s["mem"][self.t0 + self.n - 1]
        if VARIANT in ("watched_mem", "kan_reward"):
            T = x[:, :4]
            wt = np.exp(-(len(T) - 1 - np.arange(len(T))) / TAU_MEM)[:, None]
            k = ~np.isnan(T)
            mem = kan_score((np.where(k, T, 0) * wt).sum(0) / np.maximum((k * wt).sum(0), 1e-9))
        e = [kan_score(np.nanmean(x[:, :4], axis=0)), mem,
             float(np.nan_to_num(np.nanmean(x[:, 4]), nan=0.0)), float(np.mean(x[:, 5])),
             min(float(x[:, 6].sum() / mins) / 10, 2.0), min(float(x[:, 7].sum() / mins) / 10, 2.0),
             float(np.mean(x[:, 8])), float(np.mean(x[:, 9]))]
        return np.r_[o, np.nan_to_num(e)].astype(np.float32)

    def _danger(self, j):
        return float(self.sequences[self.i]["x"][self.t0 + j, COLS[VARIANT][0]])


def load_uah():
    d = pd.read_csv(os.path.join(CLEAN, "uah.csv.gz"))
    seqs = [s for s in sequences_from_clean(d, extended=True) if s["label"] in CLASSES]
    return attach(seqs, *per_second_extra(d))


def pieces(seq):
    out = []
    for a in range(0, len(seq["terms"]) - 30 + 1, HORIZON):
        p = dict(seq)
        p["t0_piece"] = a
        p["trip"] = f"{seq['trip']}@{a}"
        out.append(p)
    return out


def load_german():
    out = {}
    for name, f in GERMAN.items():
        d = pd.read_csv(os.path.join(CLEAN, f"{f}.csv.gz"))
        seqs = sequences_from_clean(d, extended=True)
        recs = sorted({str(s["group"]) for s in seqs})
        held = set(recs[::3])
        seqs = [s for s in seqs if str(s["group"]) in held and len(s["terms"]) >= 10]
        keep = {str(s["trip"]) for s in seqs}
        dd = d[d["vid"].astype(str).isin(keep)]
        seqs = attach(seqs, *per_second_extra(dd))
        test = []
        for s in seqs:
            n = min(HORIZON, len(s["terms"]))
            v = s["speed_kmh"][:n] / 3.6
            gap = s["gap_m"][:n]
            with np.errstate(invalid="ignore", divide="ignore"):
                thw = np.where(gap > 0, gap / np.maximum(v, 0.5), np.inf)
            over = s["ext"][:n, 1] >= OVER
            s = dict(s)
            s["rule_share"] = float(np.mean((thw < HEADWAY_S) | over))
            s["label"] = "aggressive" if s["rule_share"] >= 0.5 else "normal"
            test.append(s)
        out[name] = test
        print(name, len(test), "cars", flush=True)
    return out


def train(args):
    name, path, steps, variant, kappa = args
    global VARIANT, KAPPA
    VARIANT, KAPPA = variant, kappa
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(1)
    with open(path, "rb") as f:
        tr = pickle.load(f)[name]
    m = PPO("MlpPolicy", AfterEnv(tr, CLASSES), seed=0, verbose=0, ent_coef=0.01, n_steps=4096, batch_size=512, gamma=1.0)
    with torch.no_grad():
        m.policy.action_net.bias[0] += 4.0
    m.learn(total_timesteps=steps)
    out = os.path.join(DATA_DIR, f"ppo_after_{name}{tag_of(variant, kappa)}.zip")
    m.save(out)
    print("trained", name, flush=True)
    return name, out


def tag_of(variant, kappa):
    return ("" if variant == "hacked" else "_" + variant) + ("" if kappa == 5.0 else f"_k{kappa:g}")


def label_all(model, seqs, piece_starts=None):
    import torch
    env = AfterEnv(seqs, CLASSES)
    nw = len(env.waits)
    rows = []
    for i, s in enumerate(seqs):
        obs, _ = env.reset(options={"seq": i, "t0": s.get("t0_piece", 0)})
        while True:
            a = int(model.predict(obs, deterministic=True)[0])
            if a < nw and env.n >= env.max_n:
                with torch.no_grad():
                    p = model.policy.get_distribution(model.policy.obs_to_tensor(obs)[0]).distribution.probs[0].numpy()
                a = nw + int(np.argmax(p[nw:]))
            obs, _, done, _, info = env.step(a)
            if done:
                break
        rows.append({"car": s["trip"], "true": s["label"], "ppo": info["predicted"], "seconds": info["seconds"],
                     "first_second_label": info["seconds"] <= 1})
    return pd.DataFrame(rows)


def main(steps, workers, variant, kappa=5.0):
    global VARIANT, KAPPA
    VARIANT, KAPPA = variant, kappa
    from stable_baselines3 import PPO
    seqs = load_uah()
    drivers = sorted({s["group"] for s in seqs})
    data = {f"lodo_{d}": [s for s in seqs if s["group"] != d] for d in drivers}
    data["all"] = seqs
    path = os.path.join(tempfile.mkdtemp(), "uah.pkl")
    with open(path, "wb") as f:
        pickle.dump(data, f)
    with get_context("spawn").Pool(workers) as pool:
        models = dict(pool.map(train, [(n, path, steps, variant, kappa) for n in data]))
    cars, rows = [], []
    u = pd.concat([label_all(PPO.load(models[f"lodo_{d}"]), [p for s in seqs if s["group"] == d for p in pieces(s)])
                   for d in drivers]).assign(test="UAH")
    cars.append(u)
    rows.append({"test": "UAH (labelled, driver held out)", **acc(u)})
    print(rows[-1], flush=True)
    model = PPO.load(models["all"])
    for name, test in load_german().items():
        df = label_all(model, test).assign(test=name)
        cars.append(df)
        rows.append({"test": f"{name}, Germany (rule labels)", **acc(df)})
        print(rows[-1], flush=True)
    tag = tag_of(variant, kappa)
    allcars = pd.concat(cars)
    allcars.to_csv(os.path.join(DATA_DIR, f"ppo_after{tag}_cars.csv"), index=False)
    out = pd.DataFrame(rows)
    out["first_second_share"] = allcars.groupby("test")["first_second_label"].mean().reindex(
        ["UAH"] + list(GERMAN)).to_numpy()
    out.to_csv(os.path.join(DATA_DIR, f"ppo_after{tag}.csv"), index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--variant", default="hacked", choices=list(COLS))
    p.add_argument("--kappa", type=float, default=5.0)
    a = p.parse_args()
    main(a.steps, a.workers, a.variant, a.kappa)
