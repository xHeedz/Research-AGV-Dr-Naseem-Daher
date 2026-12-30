"""
Simulated drivers whose type is set beforehand ("planted"), in the traffic simulator SUMO.

    python scripts/simulate_drivers.py                                           # every set used in the paper (hours)
    python scripts/simulate_drivers.py --sets us --only highway_low --seeds 1    # one short run

Every vehicle is conservative, normal or aggressive (20 / 60 / 20%), with one parameter set per type. The type is the first
part of the vehicle name and serves as ground truth. The headways were calibrated on US 101 and, for India, on the drone
recordings of Delhi and Noida.

    highway      3 lanes narrowing to 2, 120 km/h, 1200 (low), 2400 (medium) or 4500 (jam) vehicles per hour
    weather      highway at medium density, slower speeds and weaker brakes for every type
    urban        junction with traffic lights, 50 km/h
    merge        2 lanes at 100 km/h with an on ramp
    roundabout   one lane, four arms
    autobahn     3 lanes, 2 km at 120 km/h and 2 km without a limit, 15% trucks (not scored)
    beirut       grid of city streets without traffic lights, 45% aggressive drivers, loose lane discipline
    india        arterial narrowing from 3 to 2 lanes; cars, motorcycles, auto rickshaws and heavy vehicles (not scored)
    indiajn      the same traffic at a junction with traffic lights

Writes one table per run, one row per vehicle and second, to data/simulated/<set>/:
    us, germany, india, lebanon   seeds 0 to 9
    fresh                         seeds 10 to 19 of all roads except beirut (Sections IV.B to IV.D use 15 to 19)
    unseen                        seeds 40 to 44 of all roads (Tables IV and V)
"""
import argparse
import os
import subprocess
import sys
import textwrap
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from datasets.sumo_log import per_second  # noqa: E402
from paths import SIMULATION_DIR  # noqa: E402

SUMO_HOME = os.environ.get("SUMO_HOME", "")
if not SUMO_HOME:
    import sumo
    SUMO_HOME = sumo.SUMO_HOME
    os.environ["SUMO_HOME"] = SUMO_HOME
sys.path.insert(0, os.path.join(SUMO_HOME, "tools"))
import traci  # noqa: E402
import traci.constants as tc  # noqa: E402

SUMO_BIN = os.path.join(SUMO_HOME, "bin", "sumo")
NETCONV = os.path.join(SUMO_HOME, "bin", "netconvert")
NET_DIR = os.path.join(SIMULATION_DIR, "networks")

TYPES = {                                    # tau: desired headway in s
    "conservative": dict(tau=1.26, accel=1.5, decel=3.0, speedFactor=0.9, lcAssertive=0.5, sigma=0.2),
    "normal":       dict(tau=0.84, accel=2.6, decel=4.5, speedFactor=1.0, lcAssertive=1.0, sigma=0.5),
    "aggressive":   dict(tau=0.42, accel=3.5, decel=6.0, speedFactor=1.2, lcAssertive=3.0, sigma=0.7),
}
MIX = {"conservative": 0.2, "normal": 0.6, "aggressive": 0.2}
AUTOBAHN = {"conservative": dict(lcOvertakeRight=0.0), "normal": dict(lcOvertakeRight=0.05),
            "aggressive": dict(lcOvertakeRight=0.5)}
AUTOBAHN_ALL = dict(lcKeepRight=2.0, desiredMaxSpeed=38.89)          # 140 km/h where there is no limit
TRUCK = dict(vClass="truck", maxSpeed=22.22, length=12.0, tau=1.2, accel=1.0, decel=3.5, speedFactor=1.0)
TRUCK_SHARE = 0.15
LC_SIGMA = 0.2
CAR_FOLLOW = "IDM"
MIN_GAP = 2.5
SIM_END, WARMUP, STEP = 900.0, 120.0, 0.1

DENSITY = {"low": 1200, "medium": 2400, "jam": 4500}         # highway, vehicles per hour
US = [("highway", "low"), ("highway", "medium"), ("jam", "jam"), ("urban", "medium"), ("merge", "medium"),
      ("roundabout", "medium"), ("weather", "medium")]
GERMANY, INDIAN, LEBANON = [("autobahn", "medium")], [("india", "medium"), ("indiajn", "medium")], [("beirut", "dense")]
SETS = {"us": (US, range(10)), "germany": (GERMANY, range(10)), "india": (INDIAN, range(10)), "lebanon": (LEBANON, range(10)),
        "fresh": (US + GERMANY + INDIAN, range(10, 20)), "unseen": (US + GERMANY + INDIAN + LEBANON, range(40, 45))}
BEIRUT_MIX = {"conservative": 0.10, "normal": 0.45, "aggressive": 0.45}
BEIRUT_ALL = dict(lcCooperative=0.5)
BEIRUT_MIN_GAP, BEIRUT_LC_SIGMA, BEIRUT_N, BEIRUT_BLOCK = 1.5, 0.5, 4, 150.0
INDIA = ("india", "indiajn")
INDIA_CLASSES = {
    "car":  dict(share=0.44, vClass="passenger", length=4.2, width=1.7, minGap=1.0, maxSpeed=22.2, accel_x=1.0),
    "moto": dict(share=0.41, vClass="motorcycle", length=2.0, width=0.8, minGap=0.5, maxSpeed=22.2, accel_x=1.2),
    "auto": dict(share=0.15, vClass="passenger", length=3.0, width=1.4, minGap=0.8, maxSpeed=13.9, accel_x=0.6),
}
INDIA_HEAVY = dict(vClass="truck", length=7.5, width=2.3, minGap=1.5, maxSpeed=16.7, tau=1.2, accel=1.0, decel=3.5,
                   speedFactor=1.0, sigma=0.5)
INDIA_HEAVY_SHARE = 0.10
INDIA_LC_SIGMA, INDIA_LAT_RES = 0.6, 0.4
INDIA_TELEPORT = {"india": 300, "indiajn": 60}       # s before a blocked vehicle is removed
INDIA_DEMAND = {"india": 3600, "indiajn": 900}
INDIA_SPEED_X = 0.85                         # factor on every desired speed


def _write(path, content):
    with open(path, "w", encoding="utf-8") as f:
        f.write(textwrap.dedent(content).strip() + "\n")


def _netconvert(name, nodes, edges, extra=()):
    os.makedirs(NET_DIR, exist_ok=True)
    nod, edg, net = (os.path.join(NET_DIR, f"{name}.{x}.xml") for x in ("nod", "edg", "net"))
    _write(nod, f'<?xml version="1.0"?>\n<nodes>\n{nodes}\n</nodes>')
    _write(edg, f'<?xml version="1.0"?>\n<edges>\n{edges}\n</edges>')
    subprocess.run([NETCONV, "--node-files", nod, "--edge-files", edg, "--no-turnarounds", "true",
                    "--output-file", net, *extra], check=True, capture_output=True)
    return net


def networks():
    nets = {}
    nets["highway"] = _netconvert("highway", """
  <node id="start" x="0" y="0" type="priority"/>
  <node id="drop" x="2200" y="0" type="priority"/>
  <node id="end" x="3000" y="0" type="priority"/>""", """
  <edge id="hw1" from="start" to="drop" numLanes="3" speed="33.33"/>
  <edge id="hw2" from="drop" to="end" numLanes="2" speed="33.33"/>""")
    arms = {"n": (0, 400), "s": (0, -400), "e": (400, 0), "w": (-400, 0)}
    nets["urban"] = _netconvert("urban", '  <node id="c" x="0" y="0" type="traffic_light"/>\n' + "\n".join(
        f'  <node id="{k}" x="{x}" y="{y}" type="priority"/>' for k, (x, y) in arms.items()), "\n".join(
        f'  <edge id="{k}_in" from="{k}" to="c" numLanes="2" speed="13.89"/>\n'
        f'  <edge id="{k}_out" from="c" to="{k}" numLanes="2" speed="13.89"/>' for k in arms), ["--tls.guess", "true"])
    nets["merge"] = _netconvert("merge", """
  <node id="a" x="0" y="0" type="priority"/>
  <node id="r" x="700" y="-150" type="priority"/>
  <node id="m" x="1200" y="0" type="priority"/>
  <node id="m2" x="1500" y="0" type="priority"/>
  <node id="b" x="2500" y="0" type="priority"/>""", """
  <edge id="main1" from="a" to="m" numLanes="2" speed="27.78"/>
  <edge id="ramp" from="r" to="m" numLanes="1" speed="22.22"/>
  <edge id="acc" from="m" to="m2" numLanes="3" speed="27.78"/>
  <edge id="main2" from="m2" to="b" numLanes="2" speed="27.78"/>""")
    R, L = 30.0, 330.0
    ring = {"e": (R, 0), "n": (0, R), "w": (-R, 0), "s": (0, -R)}
    outer = {"e": (L, 0), "n": (0, L), "w": (-L, 0), "s": (0, -L)}
    order = ["e", "n", "w", "s"]                       # counterclockwise (right-hand traffic)
    nodes = "\n".join(f'  <node id="r{k}" x="{x}" y="{y}" type="priority"/>' for k, (x, y) in ring.items()) + "\n" + \
        "\n".join(f'  <node id="o{k}" x="{x}" y="{y}" type="priority"/>' for k, (x, y) in outer.items())
    edges = []
    for i, k in enumerate(order):
        nk = order[(i + 1) % 4]
        a0, a1 = np.deg2rad(90 * i), np.deg2rad(90 * (i + 1))
        shape = " ".join(f"{R * np.cos(a):.2f},{R * np.sin(a):.2f}" for a in np.linspace(a0, a1, 7))
        edges.append(f'  <edge id="r_{k}{nk}" from="r{k}" to="r{nk}" numLanes="1" speed="8.33" shape="{shape}"/>')
        edges.append(f'  <edge id="{k}_in" from="o{k}" to="r{k}" numLanes="1" speed="13.89"/>')
        edges.append(f'  <edge id="{k}_out" from="r{k}" to="o{k}" numLanes="1" speed="13.89"/>')
    edges.append('  <roundabout nodes="re rn rw rs" edges="r_en r_nw r_ws r_se"/>')
    nets["roundabout"] = _netconvert("roundabout", nodes, "\n".join(edges))
    nets["autobahn"] = _netconvert("autobahn", """
  <node id="s" x="0" y="0" type="priority"/>
  <node id="l" x="2000" y="0" type="priority"/>
  <node id="e" x="4000" y="0" type="priority"/>""", """
  <edge id="abl" from="s" to="l" numLanes="3" speed="33.33"/>
  <edge id="abf" from="l" to="e" numLanes="3" speed="69.44"/>""")
    n, B = BEIRUT_N, BEIRUT_BLOCK
    nodes = "\n".join(f'  <node id="g{i}{j}" x="{i * B}" y="{j * B}" type="priority"/>' for i in range(n) for j in range(n))
    edges = []
    for i in range(n):
        for j in range(n):
            for di, dj in ((1, 0), (0, 1)):
                a, b = (i, j), (i + di, j + dj)
                if b[0] < n and b[1] < n:
                    for u, v in ((a, b), (b, a)):
                        edges.append(f'  <edge id="b_{u[0]}{u[1]}_{v[0]}{v[1]}" from="g{u[0]}{u[1]}" to="g{v[0]}{v[1]}" '
                                     f'numLanes="2" speed="13.89" priority="{2 if dj == 0 else 1}"/>')
    nets["beirut"] = _netconvert("beirut", nodes, "\n".join(edges))
    nets["india"] = _netconvert("india", """
  <node id="s" x="0" y="0" type="priority"/>
  <node id="n" x="1100" y="0" type="priority"/>
  <node id="e" x="1500" y="0" type="priority"/>""", """
  <edge id="ia1" from="s" to="n" numLanes="3" speed="13.89"/>
  <edge id="ia2" from="n" to="e" numLanes="2" speed="13.89"/>""")
    arms = {"n": (0, 300), "s": (0, -300), "e": (300, 0), "w": (-300, 0)}
    nets["indiajn"] = _netconvert("indiajn", '  <node id="c" x="0" y="0" type="traffic_light"/>\n' + "\n".join(
        f'  <node id="{k}" x="{x}" y="{y}" type="priority"/>' for k, (x, y) in arms.items()), "\n".join(
        f'  <edge id="{k}_in" from="{k}" to="c" numLanes="2" speed="13.89" priority="{2 if k in "ew" else 1}"/>\n'
        f'  <edge id="{k}_out" from="c" to="{k}" numLanes="2" speed="13.89" priority="{2 if k in "ew" else 1}"/>'
        for k in arms), ["--tls.guess", "true"])
    return nets


def beirut_routes():
    """every row and column in both directions, plus L shaped routes turning at an inner junction"""
    n = BEIRUT_N
    paths = []
    for k in range(n):
        paths.append([(i, k) for i in range(n)])
        paths.append([(k, j) for j in range(n)])
    for a in (1, 2):
        paths.append([(i, 0) for i in range(a + 1)] + [(a, j) for j in range(1, n)])
        paths.append([(0, j) for j in range(a + 1)] + [(i, a) for i in range(1, n)])
    out = []
    for p in paths:
        for q in (p, p[::-1]):
            out.append(" ".join(f"b_{u[0]}{u[1]}_{v[0]}{v[1]}" for u, v in zip(q[:-1], q[1:])))
    return [(f"br{i}", e, 1 / len(out)) for i, e in enumerate(out)]


def routes(scenario):
    """[(route_id, edges, share of the scenario demand)]"""
    if scenario in ("highway", "jam", "weather"):
        return [("r0", "hw1 hw2", 1.0)]
    if scenario == "autobahn":
        return [("r0", "abl abf", 1.0)]
    if scenario == "beirut":
        return beirut_routes()
    if scenario == "india":
        return [("r0", "ia1 ia2", 1.0)]
    if scenario == "merge":
        return [("main", "main1 acc main2", 0.8), ("onramp", "ramp acc main2", 0.2)]
    arms = ["n", "e", "s", "w"]
    out = []
    if scenario in ("urban", "indiajn"):
        for a in arms:
            for b in arms:
                if a != b:
                    out.append((f"{a}{b}", f"{a}_in {b}_out", 1 / 12))
    if scenario == "roundabout":
        order = ["e", "n", "w", "s"]
        for a in order:
            for b in order:
                if a == b:
                    continue
                i, path = order.index(a), [f"{a}_in"]
                while order[i] != b:
                    path.append(f"r_{order[i]}{order[(i + 1) % 4]}")
                    i = (i + 1) % 4
                out.append((f"{a}{b}", " ".join(path + [f"{b}_out"]), 1 / 12))
    return out


def demand(scenario, density):
    if scenario in ("highway", "weather"):
        return DENSITY[density]
    return {"jam": DENSITY["jam"], "urban": 1200, "merge": 3000, "roundabout": 1000, "autobahn": 3000,
            "beirut": 2400, **INDIA_DEMAND}[scenario]


def india_types():
    """vType lines of the Indian scenarios: driver type x vehicle class, plus the unscored heavy vehicles"""
    lines = []
    for name, p in TYPES.items():
        for cls, c in INDIA_CLASSES.items():
            q = dict(p, accel=round(p["accel"] * c["accel_x"], 2), speedFactor=round(p["speedFactor"] * INDIA_SPEED_X, 3))
            attrs = " ".join(f'{k}="{v}"' for k, v in q.items())
            lines.append(f'  <vType id="{name}_{cls}" carFollowModel="{CAR_FOLLOW}" laneChangeModel="SL2015" '
                         f'lcSigma="{INDIA_LC_SIGMA}" latAlignment="arbitrary" minGapLat="0.3" speedDev="0.1" '
                         f'vClass="{c["vClass"]}" length="{c["length"]}" width="{c["width"]}" minGap="{c["minGap"]}" '
                         f'maxSpeed="{c["maxSpeed"]}" {attrs}/>')
    attrs = " ".join(f'{k}="{v}"' for k, v in INDIA_HEAVY.items())
    lines.append(f'  <vType id="heavy" carFollowModel="{CAR_FOLLOW}" laneChangeModel="SL2015" lcSigma="{INDIA_LC_SIGMA}" '
                 f'latAlignment="arbitrary" minGapLat="0.4" speedDev="0.05" {attrs}/>')
    return lines


def india_flows(rid, vph_total):
    """flows of one route: label first in the flow id, so the label is vehicle_id.split("_")[0]"""
    lines = []
    for name, mix in MIX.items():
        for cls, c in INDIA_CLASSES.items():
            vph = vph_total * (1 - INDIA_HEAVY_SHARE) * mix * c["share"]
            lines.append(f'  <flow id="{name}_{cls}_{rid}" type="{name}_{cls}" route="{rid}" begin="0" '
                         f'end="{SIM_END - 120}" vehsPerHour="{vph:.1f}" departLane="random" departPosLat="random" '
                         f'departSpeed="desired"/>')
    lines.append(f'  <flow id="heavy_{rid}" type="heavy" route="{rid}" begin="0" end="{SIM_END - 120}" '
                 f'vehsPerHour="{vph_total * INDIA_HEAVY_SHARE:.1f}" departLane="random" departSpeed="desired"/>')
    return lines


def write_routes(path, scenario, density):
    if scenario in INDIA:
        lines = ['<?xml version="1.0"?>', "<routes>"] + india_types()
        total = demand(scenario, density)
        for rid, edges, share in routes(scenario):
            lines.append(f'  <route id="{rid}" edges="{edges}"/>')
            lines += india_flows(rid, total * share)
        lines.append("</routes>")
        _write(path, "\n".join(lines))
        return
    scale = dict(speedFactor=0.8, decel=0.7) if scenario == "weather" else {}
    lines = ['<?xml version="1.0"?>', "<routes>"]
    for name, p in TYPES.items():
        q = dict(p)
        for k, f in scale.items():
            q[k] = round(q[k] * f, 3)
        if scenario == "autobahn":
            q.update(AUTOBAHN_ALL, **AUTOBAHN[name])
        lc_sigma, min_gap = LC_SIGMA, MIN_GAP
        if scenario == "beirut":
            q.update(BEIRUT_ALL, lcAssertive=round(q["lcAssertive"] * 1.5, 2), sigma=round(min(q["sigma"] + 0.1, 1.0), 2))
            lc_sigma, min_gap = BEIRUT_LC_SIGMA, BEIRUT_MIN_GAP
        attrs = " ".join(f'{k}="{v}"' for k, v in q.items())
        lines.append(f'  <vType id="{name}" carFollowModel="{CAR_FOLLOW}" laneChangeModel="SL2015" lcSigma="{lc_sigma}" '
                     f'minGap="{min_gap}" speedDev="0.1" {attrs}/>')
    if scenario == "autobahn":
        attrs = " ".join(f'{k}="{v}"' for k, v in TRUCK.items())
        lines.append(f'  <vType id="truck" carFollowModel="{CAR_FOLLOW}" laneChangeModel="SL2015" lcSigma="{LC_SIGMA}" '
                     f'minGap="{MIN_GAP}" speedDev="0.05" lcKeepRight="2.0" {attrs}/>')
    total = demand(scenario, density)
    for rid, edges, share in routes(scenario):
        lines.append(f'  <route id="{rid}" edges="{edges}"/>')
        mixes = dict(BEIRUT_MIX if scenario == "beirut" else MIX)
        if scenario == "autobahn":
            mixes = {k: v * (1 - TRUCK_SHARE) for k, v in MIX.items()} | {"truck": TRUCK_SHARE}
        for name, mix in mixes.items():
            vph = total * share * mix
            lane = "random" if scenario in ("highway", "jam", "weather", "autobahn") else "best"
            lines.append(f'  <flow id="{name}_{rid}" type="{name}" route="{rid}" begin="0" end="{SIM_END - 120}" '
                         f'vehsPerHour="{vph:.1f}" departLane="{lane}" departSpeed="desired"/>')
    lines.append("</routes>")
    _write(path, "\n".join(lines))


def run(job):
    folder, scenario, density, seed, nets = job
    net = nets["highway" if scenario in ("jam", "weather") else scenario]
    tag = f"{scenario}_{density}_s{seed}"
    rou = os.path.join(NET_DIR, f"{tag}.rou.xml")
    write_routes(rou, scenario, density)
    traci.start([SUMO_BIN, "-n", net, "-r", rou, "--step-length", str(STEP), "--seed", str(seed),
                 "--lateral-resolution", str(INDIA_LAT_RES if scenario in INDIA else 0.8),
                 "--no-step-log", "true", "--no-warnings", "true",
                 "--collision.action", "warn", "--time-to-teleport", str(INDIA_TELEPORT.get(scenario, 300)),
                 *(["--ignore-junction-blocker", "10"] if scenario == "indiajn" else [])], label=tag)
    con = traci.getConnection(tag)
    vars_ = [tc.VAR_SPEED, tc.VAR_ACCELERATION, tc.VAR_LANEPOSITION_LAT, tc.VAR_LANE_INDEX, tc.VAR_ROAD_ID]
    rows = []
    try:
        while con.simulation.getTime() < SIM_END:
            con.simulationStep()
            for vid in con.simulation.getDepartedIDList():
                con.vehicle.subscribe(vid, vars_)
                con.vehicle.subscribeLeader(vid, 100.0)
            t = round(con.simulation.getTime(), 1)
            if t < WARMUP:
                continue
            for vid, r in con.vehicle.getAllSubscriptionResults().items():
                lead = r.get(tc.VAR_LEADER)
                if scenario in INDIA:           # SUMO leaves the smallest allowed gap out of the distance
                    parts = vid.split("_")
                    smallest = INDIA_CLASSES[parts[1]]["minGap"] if parts[0] != "heavy" else INDIA_HEAVY["minGap"]
                else:
                    smallest = BEIRUT_MIN_GAP if scenario == "beirut" else MIN_GAP
                gap = float(lead[1]) + smallest if lead and lead[0] else 0.0
                rows.append((t, vid, vid.split("_")[0], r[tc.VAR_SPEED], r[tc.VAR_ACCELERATION], gap,
                             r[tc.VAR_LANEPOSITION_LAT], r[tc.VAR_LANE_INDEX], r[tc.VAR_ROAD_ID]))
    finally:
        con.close()
    raw = pd.DataFrame(rows, columns=["t", "vehicle_id", "label", "speed_ms", "accel_ms2", "gap_m", "lat_m",
                                      "lane", "edge"])
    ps = pd.concat([per_second(g).assign(vehicle_id=v, label=g["label"].iloc[0])
                    for v, g in raw.groupby("vehicle_id", sort=False) if len(g) >= 30], ignore_index=True)
    os.makedirs(os.path.join(SIMULATION_DIR, folder), exist_ok=True)
    ps.to_csv(os.path.join(SIMULATION_DIR, folder, f"{tag}.per_second.csv.gz"), index=False)
    return f"{folder}/{tag}", raw["vehicle_id"].nunique()


def main(sets, only, seeds, workers):
    nets = networks()
    jobs = [(name, road, density, seed, nets) for name in sets for road, density in SETS[name][0]
            if not only or f"{road}_{density}" in only for seed in list(SETS[name][1])[:seeds]]
    print(f"{len(jobs)} runs")
    with Pool(workers) as pool:
        for tag, vehicles in pool.imap_unordered(run, jobs):
            print(f"{tag}: {vehicles} vehicles", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="simulate drivers of known type")
    p.add_argument("--sets", nargs="*", default=list(SETS), choices=list(SETS))
    p.add_argument("--only", nargs="*", help="roads, for example highway_low india_medium")
    p.add_argument("--seeds", type=int, default=10, help="number of seeds per road")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    main(a.sets, a.only, a.seeds, a.workers)
