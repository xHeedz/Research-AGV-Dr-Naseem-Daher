"""
Does the code still give the stored results?  One command, nothing in data/ is changed.

    python scripts/reproduce.py                 # every headline table, about 5 minutes
    python scripts/reproduce.py --only ai_opt_robust,state_vector
    python scripts/reproduce.py --sim           # also four simulations, compared second by second
    python scripts/reproduce.py --agent         # also trains the 90 agents of ppo_belief.py again (about 40 minutes)

Works on a copy of data/ (data_check/, deleted at the end). Every script runs in the order in which its inputs are
made, then each output is compared with the stored file: identical, or the largest difference of any number.
The raw recordings are needed next to the repository, see docs/reproduce.md. Output docs/reproduce_result.csv
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA, COPY = os.path.join(ROOT, "data"), os.path.join(ROOT, "data_check")
# groups run one after the other, the scripts of a group at the same time
STAGES = [
    [("build_clean_tables.py --only uah", ["clean/uah.csv.gz"])],
    [("drivesafe_compare.py", ["drivesafe_windows.csv", "drivesafe_compare.csv", "drivesafe_rules.json"])],
    [("drivesafe_windows_fixed.py", ["drivesafe_windows_fixed.csv"])],
    [("ai_opt_confidence.py", ["ai_opt_confidence.csv", "ai_opt_per_driver.csv", "formula_road_cutoffs.csv"]),
     ("ai_opt_ablation.py", ["ai_opt_ablation.csv"]), ("ai_opt_weights.py", ["ai_opt_weights.csv"]),
     ("ai_opt_noise.py", ["ai_opt_noise.csv"]), ("signal_study.py", ["signal_study.csv", "signal_study_windows.csv"]),
     ("ai_opt_robust.py", ["ai_opt_robust.csv", "ai_opt_robust_intervals.csv"])],
    [("paper_numbers.py", ["paper_numbers.csv"])],
    [("extended_index.py", ["extended_index.csv", "extended_index_weights.json"]),
     ("acceleration_study.py", ["acceleration_study.csv"]), ("constants_audit.py", ["constants_audit.csv", "constants_nested.csv"]),
     ("state_vector.py", ["state_vector.csv", "state_vector_windows.csv", "state_vector_model.json"]),
     ("ai_opt_generalize.py", ["ai_opt_generalize.csv"])],
    [("report_numbers.py", ["report_drivers.csv", "report_weights.csv", "report_noise.csv", "report_differences.csv", "report_signed.csv"]),
     ("decision_time.py", ["decision_time.csv", "decision_time_acts.csv"]),
     ("ppo_ai_opt.py --reuse", ["ppo_ai_opt.csv", "ppo_ai_opt_episodes.csv"])],
    [("transfer_three_countries.py", ["transfer_three_countries.csv", "transfer_three_countries_weights.json"]),
     ("sim_to_real.py", ["sim_to_real.csv"]), ("source_checks.py", ["source_checks.csv"]), ("us_to_german.py", ["us_to_german.csv"]),
     ("local_cutoffs.py", ["local_cutoffs.csv", "local_cutoffs_drivers.csv", "local_cutoffs_curve.csv"]),
     ("simulation_checks.py", ["simulation_checks.csv"]),
     ("ai_opt_states.py", ["ai_opt_states.csv", "ai_opt_states_examples.csv"])],
    [("transfer_real_roads.py", ["transfer_real_roads.csv"]), ("human_ratings_i80.py", ["human_ratings_i80.csv", "human_ratings_i80_agreement.csv"]),
     ("other_vehicles.py", ["other_vehicles.csv", "other_vehicles_summary.csv"])],
    [("other_vehicles.py --fused", ["other_vehicles_fused.csv"]), ("ppo_belief_summary.py", ["ppo_belief_summary.csv"]),
     ("agent_comparison.py", ["agent_comparison.csv", "ppo_november_episodes.csv"])],
]
SIM = [("roundabout", 3, "sumo_planted"), ("merge", 8, "sumo_planted"), ("urban", 16, "sumo_planted_fresh"),
       ("indiajn", 15, "sumo_planted_fresh")]


def numbers(x, p=""):
    if isinstance(x, dict):
        return {k2: v2 for k, v in x.items() for k2, v2 in numbers(v, f"{p}/{k}").items()}
    if isinstance(x, list):
        return {k2: v2 for k, v in enumerate(x) for k2, v2 in numbers(v, f"{p}/{k}").items()}
    return {p: x}


def compare(name):
    a, b = os.path.join(DATA, name), os.path.join(COPY, name)
    if not os.path.exists(a) or not os.path.exists(b):
        return "missing", np.nan
    if name.endswith(".json"):
        x, y = numbers(json.load(open(a))), numbers(json.load(open(b)))
        d = [abs(x[k] - y[k]) for k in x if k in y and isinstance(x[k], (int, float))]
        return ("identical" if x == y else "different"), max(d, default=0.0)
    x, y = pd.read_csv(a), pd.read_csv(b)
    y = y[[c for c in x if c in y]]
    if list(x.columns) != list(y.columns) or len(x) != len(y):
        return "different shape", np.nan
    if x.equals(y):
        return "identical", 0.0
    n = x.select_dtypes("number").columns
    return "different", float(np.nanmax(np.abs(x[n].to_numpy(float) - y[n].to_numpy(float)))) if len(n) else np.nan


def start(cmd):
    env = {**os.environ, "VIPP_DATA_DIR": COPY, "OMP_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1", "PYTHONWARNINGS": "ignore"}
    return subprocess.Popen([sys.executable] + cmd.split(), cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def copy_data():
    if os.path.exists(COPY):
        shutil.rmtree(COPY)
    if sys.platform == "darwin":                       # shares the disk blocks, takes no space
        subprocess.run(["cp", "-cR", DATA, COPY], check=True)
    else:
        shutil.copytree(DATA, COPY)


def main(only, sim, agent):
    copy_data()
    rows, t0 = [], time.time()
    stages = STAGES + ([[("ppo_belief.py", ["ppo_belief.csv", "ppo_belief_episodes.csv"])]] if agent else [])
    for group in stages:
        jobs = [(s, outs) for s, outs in group if not only or s.split(".")[0] in only]
        for s, outs in jobs:                           # an output that is not written again must not count as repeated
            for o in outs:
                p = os.path.join(COPY, o)
                if os.path.exists(p):
                    os.remove(p)
        run = [(s, outs, start("scripts/" + s)) for s, outs in jobs]
        for s, outs, p in run:
            err = p.communicate()[1].decode()[-300:]
            for o in outs:
                res, diff = compare(o) if p.returncode == 0 else ("script failed: " + err.strip().split("\n")[-1], np.nan)
                rows.append({"script": s, "output": o, "result": res, "largest_difference": diff})
                print(f"{res:12s} {o:42s} {s}", flush=True)
    if sim:
        for scen, seed, folder in SIM:
            out = f"check_{scen}"
            p = start(f"scripts/planted_drivers.py --only {scen} --seeds 1 --first-seed {seed} --workers 1 --out {out}")
            p.communicate()
            made = [f for f in os.listdir(os.path.join(COPY, out)) if f.endswith("per_second.csv.gz")]
            same = pd.read_csv(os.path.join(COPY, out, made[0])).equals(pd.read_csv(os.path.join(DATA, folder, made[0])))
            rows.append({"script": "planted_drivers.py", "output": made[0], "result": "identical" if same else "different",
                         "largest_difference": np.nan})
            print(rows[-1]["result"], made[0], flush=True)
    shutil.rmtree(COPY)
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(ROOT, "docs", "reproduce_result.csv"), index=False)
    ok = (r["result"] == "identical").sum()
    print(f"\n{ok} of {len(r)} outputs identical, {time.time() - t0:.0f} s")
    return 0 if ok == len(r) else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--agent", action="store_true")
    a = ap.parse_args()
    sys.exit(main([x.strip() for x in a.only.split(",") if x.strip()], a.sim, a.agent))
