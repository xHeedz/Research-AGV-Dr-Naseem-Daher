"""
Continuous planted drivers: every car gets its own aggressiveness z, drawn uniformly from 0 to 1, instead of one of
three types. Its car following and lane change parameters are interpolated between the three planted types of
scripts/planted_drivers.py (z = 0 conservative, 0.5 normal, 1 aggressive), so the ground truth has no cut-offs.

    python scripts/continuous_drivers.py [--seeds 10] [--workers 4]

Same networks, demand and logging as scripts/planted_drivers.py (medium demand; weather = highway with speedFactor
x 0.8 and decel x 0.7). Parameters are set through TraCI when the car departs. Per car the true values are kept:
z, tau, accel, decel, speedFactor, sigma, lcAssertive.
Outputs data/sumo_continuous/<scenario>_medium_s<seed>.per_second.csv.gz, data/sumo_continuous/truth.csv,
and the cleaned table data/clean/continuous.csv.gz (datasets/cleaning.py, columns z and true_<parameter> added).
"""
import argparse
import glob
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA_DIR  # noqa: E402
from planted_drivers import (CAR_FOLLOW, LC_SIGMA, MIN_GAP, NET_DIR, SIM_END, STEP, SUMO_BIN, TYPES, WARMUP,  # noqa: E402
                             demand, networks, routes, _write)
import traci  # noqa: E402
import traci.constants as tc  # noqa: E402

OUT_DIR = os.path.join(DATA_DIR, "sumo_continuous")
SCENARIOS = ("highway", "merge", "urban", "weather")
PARAMS = ("tau", "accel", "decel", "speedFactor", "sigma", "lcAssertive")


def params(z, weather=False):
    """z in [0, 1] -> parameters, piecewise linear through conservative (0), normal (0.5), aggressive (1)"""
    c, n, a = (TYPES[k] for k in ("conservative", "normal", "aggressive"))
    p = {k: (c[k] + (n[k] - c[k]) * z / 0.5) if z <= 0.5 else (n[k] + (a[k] - n[k]) * (z - 0.5) / 0.5) for k in PARAMS}
    if weather:
        p["speedFactor"] *= 0.8
        p["decel"] *= 0.7
    return p


def write_routes(path, scenario):
    q = params(0.5, scenario == "weather")
    attrs = " ".join(f'{k}="{v:.3f}"' for k, v in q.items())
    lines = ['<?xml version="1.0"?>', "<routes>",
             f'  <vType id="driver" carFollowModel="{CAR_FOLLOW}" laneChangeModel="SL2015" lcSigma="{LC_SIGMA}" '
             f'minGap="{MIN_GAP}" speedDev="0.1" {attrs}/>']
    total = demand(scenario, "medium")
    for rid, edges, share in routes(scenario):
        lines.append(f'  <route id="{rid}" edges="{edges}"/>')
        lane = "random" if scenario in ("highway", "weather") or rid == "thru" else ("0" if rid == "exit" else "best")
        lines.append(f'  <flow id="driver_{rid}" type="driver" route="{rid}" begin="0" end="{SIM_END - 120}" '
                     f'vehsPerHour="{total * share:.1f}" departLane="{lane}" departSpeed="desired"/>')
    lines.append("</routes>")
    _write(path, "\n".join(lines))


def run(job):
    scenario, seed, nets = job
    net = nets["highway" if scenario == "weather" else scenario]
    tag = f"{scenario}_medium_s{seed}"
    rou = os.path.join(NET_DIR, f"cont_{tag}.rou.xml")
    write_routes(rou, scenario)
    rng = np.random.default_rng(1000 + seed)
    traci.start([SUMO_BIN, "-n", net, "-r", rou, "--step-length", str(STEP), "--seed", str(seed),
                 "--lateral-resolution", "0.8", "--no-step-log", "true", "--no-warnings", "true",
                 "--collision.action", "warn", "--time-to-teleport", "300"], label=tag)
    con = traci.getConnection(tag)
    vars_ = [tc.VAR_SPEED, tc.VAR_ACCELERATION, tc.VAR_LANEPOSITION_LAT, tc.VAR_LANE_INDEX, tc.VAR_ROAD_ID]
    rows, truth = [], []
    try:
        while con.simulation.getTime() < SIM_END:
            con.simulationStep()
            for vid in con.simulation.getDepartedIDList():
                z = float(rng.uniform())
                p = params(z, scenario == "weather")
                con.vehicle.setTau(vid, p["tau"])
                con.vehicle.setAccel(vid, p["accel"])
                con.vehicle.setDecel(vid, p["decel"])
                con.vehicle.setSpeedFactor(vid, p["speedFactor"])
                con.vehicle.setImperfection(vid, p["sigma"])
                con.vehicle.setParameter(vid, "laneChangeModel.lcAssertive", f"{p['lcAssertive']:.3f}")
                truth.append({"vehicle_id": vid, "z": z, **p})
                con.vehicle.subscribe(vid, vars_)
                con.vehicle.subscribeLeader(vid, 100.0)
            t = round(con.simulation.getTime(), 1)
            if t < WARMUP:
                continue
            for vid, r in con.vehicle.getAllSubscriptionResults().items():
                lead = r.get(tc.VAR_LEADER)
                gap = float(lead[1]) + MIN_GAP if lead and lead[0] else 0.0
                rows.append((t, vid, "continuous", r[tc.VAR_SPEED], r[tc.VAR_ACCELERATION], gap,
                             r[tc.VAR_LANEPOSITION_LAT], r[tc.VAR_LANE_INDEX], r[tc.VAR_ROAD_ID]))
    finally:
        con.close()
    raw = pd.DataFrame(rows, columns=["t", "vehicle_id", "label", "speed_ms", "accel_ms2", "gap_m", "lat_m", "lane", "edge"])
    from datasets.sumo_log import per_second
    ps = pd.concat([per_second(g).assign(vehicle_id=v, label="continuous")
                    for v, g in raw.groupby("vehicle_id", sort=False) if len(g) >= 30], ignore_index=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    ps.to_csv(os.path.join(OUT_DIR, f"{tag}.per_second.csv.gz"), index=False)
    return tag, pd.DataFrame(truth).assign(run=tag)


def clean_table():
    from build_clean_tables import planted
    from datasets.cleaning import clean
    d = planted("sumo_continuous")
    d, _ = clean(d, "planted")
    t = pd.read_csv(os.path.join(OUT_DIR, "truth.csv"))
    t["vid"] = t["run"] + "/" + t["vehicle_id"]
    t = t.rename(columns={k: f"true_{k}" for k in PARAMS})
    d = d.merge(t[["vid", "z"] + [f"true_{k}" for k in PARAMS]], on="vid", how="inner")
    d.to_csv(os.path.join(DATA_DIR, "clean", "continuous.csv.gz"), index=False)
    print("written data/clean/continuous.csv.gz", len(d), "rows,", d["vid"].nunique(), "cars", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--clean-only", action="store_true")
    a = ap.parse_args()
    if not a.clean_only:
        nets = networks()
        js = [(s, seed, nets) for s in SCENARIOS for seed in range(a.seeds)]
        truth = []
        with Pool(a.workers) as pool:
            for tag, tr in pool.imap_unordered(run, js):
                truth.append(tr)
                print(f"  {tag}: {len(tr)} cars", flush=True)
        pd.concat(truth, ignore_index=True).to_csv(os.path.join(OUT_DIR, "truth.csv"), index=False)
    clean_table()
