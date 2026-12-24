"""
Planted driver types in SUMO: every NPC is conservative, normal or aggressive by
construction (one vType each, mix 20 / 60 / 20, label in the vehicle id), so the
index can be scored against a true label.

    python scripts/planted_drivers.py                      # every run (scenarios x densities x seeds)
    python scripts/planted_drivers.py --only highway --seeds 1 --workers 1

Scenarios (networks generated under env/sumo_scenarios/planted/):
    highway     3 lanes, 3 km, 120 km/h, lane drop 3 -> 2 at 2.2 km; densities low 1200 / medium 2400 / jam
                4500 veh/h (measured: 0%, 5% and 58% of rows before the drop below 30 km/h)
    jam         = highway at jam density (demand above the 2 lane capacity: queue, stop and go)
    urban       4 arm traffic light intersection, 2 lanes, 50 km/h
    merge       2 lane urban motorway (100 km/h) with an on ramp and a 300 m acceleration lane
    roundabout  single lane roundabout, 4 arms, 50 km/h
    weather     highway at medium density, every type with speedFactor x 0.8 and decel x 0.7
    us101       US-101 like weaving section: 5 lanes at 65 mph, on ramp onto an auxiliary lane, off ramp
                400 m later (US101_DEMAND veh/h on the main road and the ramp)
    autobahn    German style motorway: 3 lanes, 2 km at 120 km/h then 2 km without a speed limit (desired top speed
                140 km/h x speedFactor), stronger keep right rule for every type, overtaking on the right only by
                aggressive drivers (lcOvertakeRight), 15% trucks limited to 80 km/h (label "truck", not scored);
                3000 veh/h; output in data/sumo_planted_de/
    beirut      simulated Beirut style city centre (no Lebanese recordings exist yet): 4 x 4 grid of 150 m blocks,
                2 lanes each way at 50 km/h, junctions without traffic lights (priority roads), dense demand
                (2400 veh/h); driver mix shifted to aggressive (10 / 45 / 45); for every type: shorter minGap (1.5 m),
                loose lane discipline (lcSigma 0.5), more pushy lane changing (lcAssertive x 1.5, lcCooperative 0.5),
                more imprecise driving (sigma + 0.1); the type definitions themselves are unchanged, so the labels mean
                the same as elsewhere; output in data/sumo_planted_lb/
    india       Indian urban arterial, calibrated on the IIT Delhi drone trajectories (DEL_4, DEL_5, NDA_1, NDA_2):
                one direction, 3 lanes for 1.1 km then 2 lanes for 0.4 km (a narrowing, as at a bus stop), 50 km/h;
                heterogeneous traffic in the Delhi shares (cars 40%, motorcycles 37%, auto rickshaws 13%, light
                commercial vehicles, buses and trucks 10%, the last group labelled "heavy" and not scored); weak lane
                discipline (sublane model at 0.4 m, latAlignment arbitrary, lcSigma 0.6), small gaps (minGap 1.0 m
                cars, 0.5 m motorcycles, 0.8 m rickshaws); the three driver types are the same as everywhere, applied
                to cars, motorcycles and rickshaws (rickshaws: accel x 0.6, at most 50 km/h); output in
                data/sumo_planted_in/
    indiajn     the same Indian traffic at a 4 arm junction with traffic lights, 2 lanes per arm, 50 km/h (without
                lights, unsignalised left turns in lane free traffic locked the junction in half of the runs whatever
                the demand); a vehicle blocked inside the junction for 10 s is ignored by the others
                (--ignore-junction-blocker 10) and one stuck for 60 s is removed (time to teleport); output in
                data/sumo_planted_in/

Driver types: IDM car following, SL2015 sublane lane changing (--lateral-resolution 0.8);
tau / accel / decel / speedFactor / lcAssertive / sigma from the plan table. Lateral
imprecision (lcSigma 0.2) is the SAME for every type, so wave can only separate types
through lane change behaviour, not through a planted lateral parameter.

Every vehicle is logged at 10 Hz (speed, SUMO acceleration, gap to the leader + minGap,
offset from the lane centre, lane, edge). Per run the per second table (datasets/sumo_log.py)
is saved to data/sumo_planted/; the raw 10 Hz log is kept for seed 0.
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
from paths import DATA_DIR, SUMO_DIR, sumo_binary_name  # noqa: E402

SUMO_HOME = os.environ.get("SUMO_HOME", "")
if not SUMO_HOME:
    import sumo
    SUMO_HOME = sumo.SUMO_HOME
    os.environ["SUMO_HOME"] = SUMO_HOME
sys.path.insert(0, os.path.join(SUMO_HOME, "tools"))
import traci  # noqa: E402
import traci.constants as tc  # noqa: E402

SUMO_BIN = os.path.join(SUMO_HOME, "bin", sumo_binary_name())
NETCONV = os.path.join(SUMO_HOME, "bin", "netconvert")
NET_DIR = os.path.join(SUMO_DIR, "planted")
OUT_DIR = os.path.join(DATA_DIR, "sumo_planted")

TYPES = {   # plan table (part 2) with tau x 0.7: calibrated on the time headway of NGSIM US-101
    # (KS distance 0.09 to 0.11 against 0.28 to 0.31 for the table values; scripts/planted_tau_sweep.py)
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
CAR_FOLLOW = "IDM"     # car following model of every planted type (us101 sweep tries EIDM and Krauss)
MIN_GAP = 2.5
SIM_END, WARMUP, STEP = 900.0, 120.0, 0.1

# scenario -> (network, demand level -> veh/h per route group, environment of the UAH agent)
DENSITY = {"low": 1200, "medium": 2400, "jam": 4500}
US101_MAIN2_SPEED = 29.06       # m/s after the weaving section (us101 sweep tries a slower bottleneck)
US101_MAIN2_LANES = 5          # lanes after the weaving section (us101 sweep tries a lane drop)
US101_DEMAND = (7000, 1200)      # veh/h on the main road and the on ramp (us101 scenario)       # highway, veh/h entering
RUNS = ([("highway", d) for d in DENSITY] +
        [("urban", "medium"), ("merge", "medium"), ("roundabout", "medium"), ("weather", "medium"),
         ("autobahn", "medium"), ("beirut", "dense"), ("india", "medium"), ("indiajn", "medium")])
ENVIRONMENT = {"highway": "highway", "jam": "highway", "merge": "highway", "weather": "weather", "us101": "highway",
               "urban": "urban", "roundabout": "urban", "autobahn": "highway", "beirut": "urban",
               "india": "urban", "indiajn": "urban"}
BEIRUT_MIX = {"conservative": 0.10, "normal": 0.45, "aggressive": 0.45}
BEIRUT_ALL = dict(lcCooperative=0.5)
BEIRUT_MIN_GAP, BEIRUT_LC_SIGMA, BEIRUT_N, BEIRUT_BLOCK = 1.5, 0.5, 4, 150.0
OUT_DIR_LB = os.path.join(DATA_DIR, "sumo_planted_lb")
OUT_DIR_DE = os.path.join(DATA_DIR, "sumo_planted_de")
OUT_DIR_IN = os.path.join(DATA_DIR, "sumo_planted_in")
INDIA = ("india", "indiajn")
# vehicle classes of the Indian scenarios: share of the scored traffic and class attributes (Delhi drone data)
INDIA_CLASSES = {
    "car":  dict(share=0.44, vClass="passenger", length=4.2, width=1.7, minGap=1.0, maxSpeed=22.2, accel_x=1.0),
    "moto": dict(share=0.41, vClass="motorcycle", length=2.0, width=0.8, minGap=0.5, maxSpeed=22.2, accel_x=1.2),
    "auto": dict(share=0.15, vClass="passenger", length=3.0, width=1.4, minGap=0.8, maxSpeed=13.9, accel_x=0.6),
}
INDIA_HEAVY = dict(vClass="truck", length=7.5, width=2.3, minGap=1.5, maxSpeed=16.7, tau=1.2, accel=1.0, decel=3.5,
                   speedFactor=1.0, sigma=0.5)
INDIA_HEAVY_SHARE = 0.10
INDIA_LC_SIGMA, INDIA_LAT_RES = 0.6, 0.4
INDIA_LAT_ALIGN = {"india": "arbitrary", "indiajn": "arbitrary"}     # lateral alignment of the Indian vehicles
INDIA_TELEPORT = {"india": 300, "indiajn": 60}       # seconds stuck before SUMO removes a vehicle (junction: 60 s, else gridlock)
INDIA_DEMAND = {"india": 3600, "indiajn": 900}
INDIA_SPEED_X = 0.85         # factor on every speedFactor in the Indian scenarios: KS 0.12 (speed), 0.13 (headway) against Delhi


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
    # US-101 like weaving section: 5 lanes at 65 mph, on ramp joining an auxiliary lane, off ramp 400 m later
    nets["us101"] = _netconvert("us101", """
  <node id="a" x="0" y="0" type="priority"/>
  <node id="r" x="800" y="-150" type="priority"/>
  <node id="m" x="1000" y="0" type="priority"/>
  <node id="m2" x="1400" y="0" type="priority"/>
  <node id="x" x="1600" y="-150" type="priority"/>
  <node id="b" x="2600" y="0" type="priority"/>""", f"""
  <edge id="main1" from="a" to="m" numLanes="5" speed="29.06"/>
  <edge id="ramp" from="r" to="m" numLanes="1" speed="22.22"/>
  <edge id="aux" from="m" to="m2" numLanes="6" speed="29.06"/>
  <edge id="main2" from="m2" to="b" numLanes="{US101_MAIN2_LANES}" speed="{US101_MAIN2_SPEED}"/>
  <edge id="off" from="m2" to="x" numLanes="1" speed="22.22"/>""")
    nets["autobahn"] = _netconvert("autobahn", """
  <node id="s" x="0" y="0" type="priority"/>
  <node id="l" x="2000" y="0" type="priority"/>
  <node id="e" x="4000" y="0" type="priority"/>""", """
  <edge id="abl" from="s" to="l" numLanes="3" speed="33.33"/>
  <edge id="abf" from="l" to="e" numLanes="3" speed="69.44"/>""")
    # Beirut style grid: nodes g{i}{j}, two way edges b_{from}_{to}, 2 lanes, 50 km/h, priority junctions (no lights)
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
    if scenario == "us101":      # shares of US101_DEMAND (main, ramp); 10% of each leaves at the off ramp
        m, r = US101_DEMAND
        tot = m + r
        return [("thru", "main1 aux main2", 0.9 * m / tot), ("exit", "main1 aux off", 0.1 * m / tot),
                ("rthru", "ramp aux main2", 0.9 * r / tot), ("rexit", "ramp aux off", 0.1 * r / tot)]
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
    if scenario == "us101":
        return sum(US101_DEMAND)
    return {"jam": DENSITY["jam"], "urban": 1200, "merge": 3000, "roundabout": 1000, "autobahn": 3000,
            "beirut": 2400, **INDIA_DEMAND}[scenario]


def india_types(scenario="india"):
    """vType lines of the Indian scenarios: driver type x vehicle class, plus the unscored heavy vehicles"""
    lines = []
    for name, p in TYPES.items():
        for cls, c in INDIA_CLASSES.items():
            q = dict(p, accel=round(p["accel"] * c["accel_x"], 2), speedFactor=round(p["speedFactor"] * INDIA_SPEED_X, 3))
            attrs = " ".join(f'{k}="{v}"' for k, v in q.items())
            lines.append(f'  <vType id="{name}_{cls}" carFollowModel="{CAR_FOLLOW}" laneChangeModel="SL2015" '
                         f'lcSigma="{INDIA_LC_SIGMA}" latAlignment="{INDIA_LAT_ALIGN[scenario]}" minGapLat="0.3" speedDev="0.1" '
                         f'vClass="{c["vClass"]}" length="{c["length"]}" width="{c["width"]}" minGap="{c["minGap"]}" '
                         f'maxSpeed="{c["maxSpeed"]}" {attrs}/>')
    attrs = " ".join(f'{k}="{v}"' for k, v in INDIA_HEAVY.items())
    lines.append(f'  <vType id="heavy" carFollowModel="{CAR_FOLLOW}" laneChangeModel="SL2015" lcSigma="{INDIA_LC_SIGMA}" '
                 f'latAlignment="{INDIA_LAT_ALIGN[scenario]}" minGapLat="0.4" speedDev="0.05" {attrs}/>')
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
        lines = ['<?xml version="1.0"?>', "<routes>"] + india_types(scenario)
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
            # highway family: random start lane, so traffic has to merge at the lane drop ("best" would put
            # every car in the lanes that continue and cap insertion at their capacity)
            lane = "random" if scenario in ("highway", "jam", "weather", "autobahn") or rid == "thru" else "best"
            if rid == "exit":       # cars bound for the off ramp start on the right, as drivers who plan ahead:
                lane = "0"          # starting anywhere made them stop at the end of the auxiliary lane and deadlock it
            lines.append(f'  <flow id="{name}_{rid}" type="{name}" route="{rid}" begin="0" end="{SIM_END - 120}" '
                         f'vehsPerHour="{vph:.1f}" departLane="{lane}" departSpeed="desired"/>')
    lines.append("</routes>")
    _write(path, "\n".join(lines))


def run(job):
    scenario, density, seed, nets = job[:4]
    out_override = job[4] if len(job) > 4 else None        # folder for fresh test seeds (scripts/transfer_three_countries.py)
    net = nets["highway" if scenario in ("jam", "weather") else scenario]
    tag = f"{scenario}_{density}_s{seed}"
    rou = os.path.join(NET_DIR, f"{tag}.rou.xml")
    write_routes(rou, scenario, density)
    traci.start([SUMO_BIN, "-n", net, "-r", rou, "--step-length", str(STEP), "--seed", str(seed),
                 "--lateral-resolution", str(INDIA_LAT_RES if scenario in INDIA else 0.8), "--no-step-log", "true", "--no-warnings", "true",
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
                if scenario in INDIA:           # minGap of the follower's class (car, moto, auto, heavy)
                    parts = vid.split("_")
                    mg = INDIA_CLASSES[parts[1]]["minGap"] if parts[0] != "heavy" else INDIA_HEAVY["minGap"]
                else:
                    mg = BEIRUT_MIN_GAP if scenario == "beirut" else MIN_GAP
                gap = float(lead[1]) + mg if lead and lead[0] else 0.0
                rows.append((t, vid, vid.split("_")[0], r[tc.VAR_SPEED], r[tc.VAR_ACCELERATION], gap,
                             r[tc.VAR_LANEPOSITION_LAT], r[tc.VAR_LANE_INDEX], r[tc.VAR_ROAD_ID]))
    finally:
        con.close()
    raw = pd.DataFrame(rows, columns=["t", "vehicle_id", "label", "speed_ms", "accel_ms2", "gap_m", "lat_m",
                                      "lane", "edge"])
    from datasets.sumo_log import per_second
    ps = pd.concat([per_second(g).assign(vehicle_id=v, label=g["label"].iloc[0])
                    for v, g in raw.groupby("vehicle_id", sort=False) if len(g) >= 30], ignore_index=True)
    out_dir = out_override or {"autobahn": OUT_DIR_DE, "beirut": OUT_DIR_LB, "india": OUT_DIR_IN,
                               "indiajn": OUT_DIR_IN}.get(scenario, OUT_DIR)
    os.makedirs(out_dir, exist_ok=True)
    ps.to_csv(os.path.join(out_dir, f"{tag}.per_second.csv.gz"), index=False)
    if seed == 0:
        raw.to_csv(os.path.join(out_dir, f"{tag}.raw10hz.csv.gz"), index=False)
    return tag, len(raw), raw["vehicle_id"].nunique()


def jobs(only=None, seeds=10, first_seed=0, out_dir=None):
    nets = networks()
    out = []
    for scenario, density in RUNS:
        if scenario == "highway" and density == "jam":
            scenario = "jam"
        if only and scenario not in only:
            continue
        out += [(scenario, density, s, nets) + ((out_dir,) if out_dir else ()) for s in range(first_seed, first_seed + seeds)]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="folder under data/ for every output (fresh test seeds)")
    a = ap.parse_args()
    js = jobs(a.only, a.seeds, a.first_seed, os.path.join(DATA_DIR, a.out) if a.out else None)
    print(f"{len(js)} runs")
    with Pool(a.workers) as pool:
        for tag, n, nv in pool.imap_unordered(run, js):
            print(f"  {tag}: {n:,} rows at 10 Hz, {nv} vehicles", flush=True)
