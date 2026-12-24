"""
SUMO runs with planted driver types that also log where every car is, so that one car (the ego) can watch the cars
around it (Dr. Daher, 25 Nov: classify other vehicles, starting from the six around the ego).

    python scripts/neighbour_sim.py [--seeds 3]

Same networks, driver types and settings as scripts/planted_drivers.py (highway medium, urban medium, autobahn
medium), logged once per second: position along the lane, lane index, edge, speed, acceleration, lateral offset,
gap to the leader. Outputs data/sumo_neighbours/<scenario>_s<seed>.csv.gz
"""
import argparse
import os
import sys
from multiprocessing import Pool

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import planted_drivers as P  # noqa: E402
from planted_drivers import tc, traci  # noqa: E402

OUT = os.path.join(P.DATA_DIR, "sumo_neighbours")
RUNS = [("highway", "medium"), ("urban", "medium"), ("autobahn", "medium")]


def run(job):
    scenario, density, seed, nets = job
    tag = f"{scenario}_s{seed}"
    rou = os.path.join(P.NET_DIR, f"nb_{tag}.rou.xml")
    P.write_routes(rou, scenario, density)
    traci.start([P.SUMO_BIN, "-n", nets[scenario], "-r", rou, "--step-length", str(P.STEP), "--seed", str(seed),
                 "--lateral-resolution", "0.8", "--no-step-log", "true", "--no-warnings", "true",
                 "--collision.action", "warn", "--time-to-teleport", "300"], label="nb_" + tag)
    con = traci.getConnection("nb_" + tag)
    vars_ = [tc.VAR_SPEED, tc.VAR_ACCELERATION, tc.VAR_LANEPOSITION_LAT, tc.VAR_LANE_INDEX, tc.VAR_ROAD_ID,
             tc.VAR_LANEPOSITION]
    rows = []
    try:
        while con.simulation.getTime() < P.SIM_END:
            con.simulationStep()
            for vid in con.simulation.getDepartedIDList():
                con.vehicle.subscribe(vid, vars_)
                con.vehicle.subscribeLeader(vid, 100.0)
            t = round(con.simulation.getTime(), 1)
            if t < P.WARMUP or abs(t - round(t)) > 1e-6:
                continue
            for vid, r in con.vehicle.getAllSubscriptionResults().items():
                lead = r.get(tc.VAR_LEADER)
                gap = float(lead[1]) + P.MIN_GAP if lead and lead[0] else 0.0
                rows.append((t, vid, vid.split("_")[0], r[tc.VAR_SPEED], r[tc.VAR_ACCELERATION], gap,
                             r[tc.VAR_LANEPOSITION_LAT], r[tc.VAR_LANE_INDEX], r[tc.VAR_ROAD_ID], r[tc.VAR_LANEPOSITION]))
    finally:
        con.close()
    d = pd.DataFrame(rows, columns=["t", "vid", "label", "speed_ms", "accel_ms2", "gap_m", "lat_m", "lane", "edge", "pos_m"])
    os.makedirs(OUT, exist_ok=True)
    d.to_csv(os.path.join(OUT, f"{tag}.csv.gz"), index=False)
    return tag, len(d), d["vid"].nunique()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    nets = P.networks()
    js = [(s, d, k, nets) for s, d in RUNS for k in range(a.seeds)]
    with Pool(3) as pool:
        for tag, n, nv in pool.imap_unordered(run, js):
            print(tag, n, "rows", nv, "vehicles", flush=True)
