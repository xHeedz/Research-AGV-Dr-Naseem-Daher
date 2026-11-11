"""
German transfer repeated over several training seeds, and each highD proxy rule on its own.

    python scripts/german_seeds.py [--steps 1000000] [--seeds 0 1 2]

1. the four agents of scripts/german_transfer.py (A old inputs, B + relative speeds and physics, C + German data and
   country one hot, D German data only), each trained with every seed, tested on autobahn seeds 7 to 9
   -> data/german_seeds.csv (one row per agent and seed)
2. highD: tailgating (headway under 0.9 s) and speeding (20% over the limit) as separate proxy labels, AUC of the
   reference and extended formula without the term that defines the rule -> data/german_highd_rules.csv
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
from datasets.signals import EXT_COLS, add_signals  # noqa: E402
from datasets.windows import TERM_COLS, per_second_terms  # noqa: E402
from env.labeling_ref import COUNTRY_FEATURES, LabelingRefEnv, evaluate, run_policy, sequences_from_clean  # noqa: E402
from fit_reference_weights import scores_all  # noqa: E402
from german_transfer import BASE, CLEAN, REL, auc, formula_weights  # noqa: E402
from state_reward_ablation import CLASSES, TEST_SEEDS, train_agent  # noqa: E402


def agents(steps, seeds):
    other = sequences_from_clean(pd.read_csv(os.path.join(CLEAN, "planted.csv.gz")), extended=True)
    de = [s for s in sequences_from_clean(pd.read_csv(os.path.join(CLEAN, "planted_de.csv.gz")), extended=True)
          if s["label"] in CLASSES]
    o_tr = [s for s in other if s["group"] not in TEST_SEEDS]
    de_tr = [s for s in de if s["group"] not in TEST_SEEDS]
    de_te = [s for s in de if s["group"] in TEST_SEEDS and len(s["terms"]) >= 60]
    runs = [("A_naive", o_tr, BASE), ("B_relative", o_tr, REL), ("C_de_onehot", o_tr + de_tr, REL + COUNTRY_FEATURES),
            ("D_de_only", de_tr, REL)]
    out = os.path.join(DATA_DIR, "german_seeds.csv")
    rows = pd.read_csv(out).to_dict("records") if os.path.exists(out) else []
    done = {(r["agent"], r["seed"]) for r in rows}
    for seed in seeds:
        for name, tr, feats in runs:
            if (name, seed) in done:
                continue
            t = time.time()
            cfg = dict(features=feats, wait5=True, risk=True)
            model = train_agent("ppo", LabelingRefEnv(tr, CLASSES, **cfg), steps, seed)
            _, m = evaluate(de_te, *run_policy(model, LabelingRefEnv(de_te, CLASSES, **cfg), len(de_te)))
            rows.append({"agent": name, "seed": seed, **m})
            pd.DataFrame(rows).to_csv(out, index=False)
            print(f"{name} seed {seed}: balanced {m['balanced_acc']:.3f}, {m['seconds']:.1f} s ({time.time() - t:.0f} s)",
                  flush=True)
    r = pd.DataFrame(rows)
    print(r.groupby("agent")["balanced_acc"].agg(["mean", "std", "min", "max", "count"]).round(3).to_string())


def highd_rules():
    d = add_signals(per_second_terms(pd.read_csv(os.path.join(CLEAN, "highd.csv.gz"))))
    v = d["speed_kmh"] / 3.6
    thw = np.where(d["gap_m"] > 0, d["gap_m"] / v.clip(lower=0.5), np.inf)
    d["tailgate"] = (thw < 0.9).astype(float)
    d["speeding"] = (d["rel_limit"] >= 0.2).astype(float)
    d["following"] = (thw < 3.0).astype(float)
    d["win"] = ((d["t"] - d.groupby("vid")["t"].transform("min")) // 10).astype(int)
    g = d.groupby(["vid", "win"])
    w = g[TERM_COLS + EXT_COLS + ["tailgate", "speeding", "following"]].mean()
    w = w[g.size() >= 8]
    ref, ext = formula_weights()
    names = ["speed", "accel2", "gap2", "lane", "ttc", "rel_limit", "rel_traffic", "idm"]
    rows = []
    # each rule: aggressive = the rule broken in half the window; calm = following (headway under 3 s), no rule broken
    for rule, col, drop in (("tailgating", "tailgate", [2]), ("speeding", "speeding", [0, 5])):
        aggr = w[col] >= 0.5
        calm = (w["tailgate"] == 0) & (w["speeding"] == 0) & (w["following"] >= 0.5)
        sub = w[aggr | calm]
        y = aggr[sub.index].to_numpy(int)
        T = sub[TERM_COLS + EXT_COLS].to_numpy()
        row = {"rule": rule, "windows": len(sub), "share_broken": float(y.mean()),
               "without": " and ".join(names[i] for i in drop)}
        for n, wt in (("reference", ref), ("extended", ext)):
            wo = wt.copy()
            wo[drop] = 0.0
            row[f"auc_{n}"] = auc(scores_all(T, wo[None])[:, 0], y)
        for i, n in enumerate(names):
            if i not in drop:
                row[f"single_{n}"] = auc(T[:, i], y)
        rows.append(row)
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(DATA_DIR, "german_highd_rules.csv"), index=False)
    print(r.round(3).T.to_string(), flush=True)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--skip-agents", action="store_true")
    a = p.parse_args()
    highd_rules()
    if not a.skip_agents:
        agents(a.steps, a.seeds)
