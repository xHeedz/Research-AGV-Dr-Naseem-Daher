"""
Moving the index to Lebanon, on a simulated Beirut style city centre (scripts/planted_drivers.py, scenario beirut;
data/clean/planted_lb.csv.gz). No Lebanese recordings exist yet, so this is a stress test, not a validation.

    python scripts/beirut_transfer.py [--steps 1000000]

Same questions as the German step (scripts/german_transfer.py), Beirut seeds 7 to 9 as the test set:
1. formulas: reference and extended AUC (aggressive vs normal, normal vs conservative) on Beirut, on the other roads
   (planted test seeds) and on the autobahn (planted_de test seeds)
2. cut-offs: share of each type flagged aggressive at the fixed cut-off; balanced accuracy of the fixed cut-offs
   (19 / 27.5) against local cut-offs fitted on Beirut seeds 0 to 6 (Youden J, same rule as the global fit)
3. agents (PPO, risk reward, wait 1 s / 5 s): A_naive and B_relative trained on the other roads only
   (data/german_A_naive.zip, data/german_B_relative.zip, never saw Beirut), B + Beirut (other roads + Beirut seeds 0
   to 6, B's inputs) and Beirut only (Beirut seeds 0 to 6)
Outputs data/beirut_transfer.csv, data/beirut_cutoffs.csv
"""
import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA_DIR  # noqa: E402
from datasets.signals import EXT_COLS  # noqa: E402
from datasets.windows import TERM_COLS, windows  # noqa: E402
from env.labeling_ref import EXT_FEATURES, LabelingRefEnv, evaluate, run_policy, sequences_from_clean  # noqa: E402
from fit_reference_weights import auc_cols, scores_all, youden  # noqa: E402
from model.aggressiveness_model import REF_CUTOFFS, REF_WEIGHTS  # noqa: E402
from state_reward_ablation import CLASSES, STATES, TEST_SEEDS, train_agent  # noqa: E402

CLEAN = os.path.join(DATA_DIR, "clean")
BASE = STATES["small6"]
REL = BASE + EXT_FEATURES
MIN_S = 30          # Beirut trips are short (median about 40 s): test cars with at least 30 s


def auc(s, y):
    return float(auc_cols(np.asarray(s, float)[:, None], np.asarray(y))[0])


def weights():
    ref = np.r_[np.asarray(REF_WEIGHTS), np.zeros(len(EXT_COLS))]
    ext = np.asarray(json.load(open(os.path.join(DATA_DIR, "extended_weights.json")))["weights"])
    return {"reference": ref, "extended": ext}


def window_table(name, seeds):
    w = windows(pd.read_csv(os.path.join(CLEAN, f"{name}.csv.gz")), extended=True)
    w = w[w["group"].astype(int).isin(seeds)]
    W = weights()
    T = w[TERM_COLS + EXT_COLS].to_numpy()
    for k, v in W.items():
        w[k] = scores_all(T, v[None])[:, 0]
    return w


def balanced(score, label, lo, hi):
    pred = np.where(score < lo, "conservative", np.where(score < hi, "normal", "aggressive"))
    return float(np.mean([np.mean(pred[label == c] == c) for c in CLASSES if (label == c).any()]))


def formulas_and_cutoffs():
    rows, cut = [], []
    worlds = {"other roads (SUMO, US calibrated)": window_table("planted", TEST_SEEDS),
              "German autobahn (SUMO)": window_table("planted_de", TEST_SEEDS),
              "Beirut (SUMO)": window_table("planted_lb", TEST_SEEDS)}
    for world, w in worlds.items():
        for k in ("reference", "extended"):
            r = {"world": world, "formula": k}
            for pos, neg in (("aggressive", "normal"), ("normal", "conservative")):
                m = w["label"].isin([pos, neg])
                r[f"auc_{pos[0].upper()}_vs_{neg[0].upper()}"] = auc(w.loc[m, k], (w.loc[m, "label"] == pos).astype(int))
            rows.append(r)
        s, lab = w["reference"].to_numpy(), w["label"].to_numpy()
        c = {"world": world, "windows": len(w), "median_speed_kmh": float(w["speed_kmh"].median())}
        for t in CLASSES:
            c[f"flagged_{t}"] = float(np.mean(s[lab == t] >= REF_CUTOFFS[1]))
            c[f"median_score_{t}"] = float(np.nanmedian(s[lab == t]))
        c["balanced_fixed_cutoffs"] = balanced(s, lab, *REF_CUTOFFS)
        cut.append(c)
    # local cut-offs for Beirut: fitted on seeds 0 to 6, tested on 7 to 9
    fit = window_table("planted_lb", tuple(range(7)))
    hi = youden(fit.loc[fit["label"].isin(["aggressive", "normal"]), "reference"],
                (fit.loc[fit["label"].isin(["aggressive", "normal"]), "label"] == "aggressive").astype(int))
    lo = youden(fit.loc[fit["label"].isin(["normal", "conservative"]), "reference"],
                (fit.loc[fit["label"].isin(["normal", "conservative"]), "label"] == "normal").astype(int))
    w = worlds["Beirut (SUMO)"]
    cut[-1].update({"local_cutoffs": f"{lo:.1f} / {hi:.1f}",
                    "balanced_local_cutoffs": balanced(w["reference"].to_numpy(), w["label"].to_numpy(), lo, hi)})
    return rows, cut


def agents(steps):
    from stable_baselines3 import PPO
    lb = [s for s in sequences_from_clean(pd.read_csv(os.path.join(CLEAN, "planted_lb.csv.gz")), extended=True)
          if s["label"] in CLASSES]
    lb_tr = [s for s in lb if s["group"] not in TEST_SEEDS]
    lb_te = [s for s in lb if s["group"] in TEST_SEEDS and len(s["terms"]) >= MIN_S]
    print(f"Beirut train {len(lb_tr)}, test {len(lb_te)} cars", flush=True)
    rows = []
    for name, feats in (("A_naive", BASE), ("B_relative", REL)):
        cfg = dict(features=feats, wait5=True, risk=True)
        model = PPO.load(os.path.join(DATA_DIR, f"german_{name}.zip"))
        _, m = evaluate(lb_te, *run_policy(model, LabelingRefEnv(lb_te, CLASSES, **cfg), len(lb_te)))
        rows.append({"agent": f"{name} (other roads only)", "inputs": len(feats), **m})
        print(rows[-1]["agent"], round(m["balanced_acc"], 3), flush=True)
    other = sequences_from_clean(pd.read_csv(os.path.join(CLEAN, "planted.csv.gz")), extended=True)
    o_tr = [s for s in other if s["group"] not in TEST_SEEDS]
    for name, tr in (("B + Beirut (other roads + Beirut seeds 0 to 6)", o_tr + lb_tr),
                     ("Beirut only (Beirut seeds 0 to 6)", lb_tr)):
        cfg = dict(features=REL, wait5=True, risk=True)
        model = train_agent("ppo", LabelingRefEnv(tr, CLASSES, **cfg), steps, 0)
        _, m = evaluate(lb_te, *run_policy(model, LabelingRefEnv(lb_te, CLASSES, **cfg), len(lb_te)))
        rows.append({"agent": name, "inputs": len(REL), **m})
        print(name, round(m["balanced_acc"], 3), flush=True)
    return rows


def main(steps):
    f, c = formulas_and_cutoffs()
    print(pd.DataFrame(f).round(3).to_string(index=False))
    print(pd.DataFrame(c).round(3).T.to_string())
    pd.DataFrame(c).to_csv(os.path.join(DATA_DIR, "beirut_cutoffs.csv"), index=False)
    a = agents(steps)
    out = pd.DataFrame([{"kind": "formula", **r} for r in f] + [{"kind": "agent", **r} for r in a])
    out.to_csv(os.path.join(DATA_DIR, "beirut_transfer.csv"), index=False)
    print(pd.DataFrame(a).round(3).to_string(index=False))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1_000_000)
    main(p.parse_args().steps)
