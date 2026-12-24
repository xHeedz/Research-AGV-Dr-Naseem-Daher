"""
Intervention from the index components (Dr. Kurdahi, Oct 2026), as a SUMO what-if on the planted drivers. No ego car:
the index runs on every simulated car, and a car it flags is damped according to the component that drives its score.

    python scripts/intervention_sumo.py [--seeds 0 1 2] [--workers 6] [--actions accel prox speed] [--tag _name]

Every second, per car: reference score of the last 10 s (model/aggressiveness_model reference_terms, highway mix).
Flagged = score at or above the aggressive cut-off after at least 5 s. Dominant component = largest weight x term:
  accel  -> throttle damping: max acceleration 1.5 m/s^2 (the conservative type's)
  prox   -> keep distance: desired headway tau 1.26 s (the conservative type's)
  speed  -> speed factor 1.0 (no faster than the limit)
  wave   -> no action
Each intervention lasts 10 s and is renewed while the car stays flagged, then the car's own type values come back.
Same scenario, seed and demand with and without intervention (condition "off" still computes the flags).
Measured from 120 s to 900 s, every second, every car: share of car seconds with TTC under 3 s, hard braking
(acceleration below -4 m/s^2) per car hour, mean speed; flags and interventions per true type.
Outputs data/intervention_sumo.csv (per run), data/intervention_flags.csv (per run and true type)
"""
import argparse
import os
import sys
from collections import defaultdict, deque
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA_DIR  # noqa: E402
from planted_drivers import MIN_GAP, NET_DIR, SIM_END, STEP, SUMO_BIN, TYPES, WARMUP, networks, write_routes  # noqa: E402
import traci  # noqa: E402
import traci.constants as tc  # noqa: E402
from model.aggressiveness_model import REF_CUTOFFS, REF_WEIGHTS, reference_terms  # noqa: E402

PARTS = ("speed", "accel", "prox", "wave")
ACTION = {"accel": ("setAccel", 1.5, "accel"), "prox": ("setTau", 1.26, "tau"), "speed": ("setSpeedFactor", 1.0, "speedFactor")}
HOLD_S = 10


def run(job):
    scenario, seed, condition, nets, actions = job
    tag = f"interv_{scenario}_s{seed}_{condition}"
    rou = os.path.join(NET_DIR, f"{tag}.rou.xml")
    write_routes(rou, scenario, "medium")
    traci.start([SUMO_BIN, "-n", nets[scenario], "-r", rou, "--step-length", str(STEP), "--seed", str(seed),
                 "--lateral-resolution", "0.8", "--no-step-log", "true", "--no-warnings", "true",
                 "--collision.action", "warn", "--time-to-teleport", "300"], label=tag)
    con = traci.getConnection(tag)
    vars_ = [tc.VAR_SPEED, tc.VAR_ACCELERATION, tc.VAR_LANEPOSITION_LAT]
    buf = defaultdict(lambda: deque(maxlen=10))
    until = {}                                  # vid -> (action key, end time)
    w = np.asarray(REF_WEIGHTS, float)
    m = {"car_s": 0, "ttc3": 0, "hard_brake": 0, "speed_sum": 0.0, "collisions": 0}
    flags = defaultdict(lambda: defaultdict(int))
    seen = defaultdict(set)
    k = 0
    try:
        while con.simulation.getTime() < SIM_END:
            con.simulationStep()
            k += 1
            for vid in con.simulation.getDepartedIDList():
                con.vehicle.subscribe(vid, vars_)
                con.vehicle.subscribeLeader(vid, 100.0)
            t = con.simulation.getTime()
            m["collisions"] += con.simulation.getCollidingVehiclesNumber() if t >= WARMUP else 0
            if k % int(round(1 / STEP)):
                continue
            res = con.vehicle.getAllSubscriptionResults()
            for vid, r in res.items():
                label = vid.split("_")[0]
                v, a = r[tc.VAR_SPEED], r[tc.VAR_ACCELERATION]
                lead = r.get(tc.VAR_LEADER)
                gap = float(lead[1]) + MIN_GAP if lead and lead[0] else 0.0
                buf[vid].append((v * 3.6, a, gap, r[tc.VAR_LANEPOSITION_LAT]))
                if t >= WARMUP:
                    seen[label].add(vid)
                    m["car_s"] += 1
                    m["speed_sum"] += v
                    m["hard_brake"] += a < -4.0
                    if lead and lead[0] in res:
                        dv = v - res[lead[0]][tc.VAR_SPEED]
                        m["ttc3"] += dv > 0.1 and gap / dv < 3.0
                if len(buf[vid]) < 5:
                    continue
                x = np.array(buf[vid])
                T = np.nanmean(reference_terms(x[:, 0], x[:, 1], x[:, 2], x[:, 3], "highway"), axis=0)
                kn = ~np.isnan(T)
                score = 100 * (w[kn] * T[kn]).sum() / w[kn].sum()
                if score < REF_CUTOFFS[1]:
                    if vid in until and t >= until[vid][1]:
                        key = until.pop(vid)[0]
                        getattr(con.vehicle, ACTION[key][0])(vid, TYPES[label][ACTION[key][2]])
                    continue
                part = PARTS[int(np.argmax(np.where(kn, w * T, -1)))]
                if t >= WARMUP:
                    flags[label]["flag_s"] += 1
                    flags[label][f"dominant_{part}"] += 1
                    seen[f"flagged_{label}"].add(vid)
                if condition == "on" and part in actions:
                    if vid in until and until[vid][0] != part:
                        old = until[vid][0]
                        getattr(con.vehicle, ACTION[old][0])(vid, TYPES[label][ACTION[old][2]])
                    getattr(con.vehicle, ACTION[part][0])(vid, ACTION[part][1])
                    until[vid] = (part, t + HOLD_S)
            for vid in [v for v in buf if v not in res]:
                buf.pop(vid)
                until.pop(vid, None)
    finally:
        con.close()
    hours = m["car_s"] / 3600
    row = {"scenario": scenario, "seed": seed, "condition": condition, "actions": "+".join(actions) if condition == "on" else "", "car_hours": hours,
           "ttc_under_3s_share": m["ttc3"] / m["car_s"], "hard_brakes_per_car_hour": m["hard_brake"] / hours,
           "mean_speed_kmh": 3.6 * m["speed_sum"] / m["car_s"], "collisions": m["collisions"]}
    frows = [{"scenario": scenario, "seed": seed, "condition": condition, "type": lab, "cars": len(seen[lab]),
              "flagged_cars": len(seen[f"flagged_{lab}"]), **dict(flags[lab])} for lab in TYPES]
    return row, frows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--scenarios", nargs="+", default=["highway", "merge"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--actions", nargs="+", default=list(ACTION), choices=list(ACTION))
    ap.add_argument("--tag", default="", help="suffix of the output files")
    a = ap.parse_args()
    nets = networks()
    js = [(s, seed, c, nets, a.actions) for s in a.scenarios for seed in a.seeds for c in ("off", "on")]
    rows, frows = [], []
    with Pool(a.workers) as pool:
        for row, fr in pool.imap_unordered(run, js):
            rows.append(row)
            frows += fr
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    r = pd.DataFrame(rows).sort_values(["scenario", "seed", "condition"])
    r.to_csv(os.path.join(DATA_DIR, f"intervention_sumo{a.tag}.csv"), index=False)
    pd.DataFrame(frows).fillna(0).to_csv(os.path.join(DATA_DIR, f"intervention_flags{a.tag}.csv"), index=False)
    print(r.groupby(["scenario", "condition"])[["ttc_under_3s_share", "hard_brakes_per_car_hour", "mean_speed_kmh",
                                                "collisions"]].mean().round(4).to_string())
