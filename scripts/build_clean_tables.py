"""
Turns the recordings and the simulation logs into cleaned tables with one row per vehicle and second.

    python scripts/build_clean_tables.py                      # every source that is present
    python scripts/build_clean_tables.py --only uah,highd

Input: data/recordings/ (docs/datasets.md) and data/simulated/ (scripts/simulate_drivers.py).
Output: data/clean/<source>.csv.gz with the columns below, and data/clean/ahead_<source>.csv.gz with the inputs of the
vehicle ahead for rounD and for Delhi and Noida (complete_model/vehicle_ahead.py).
"""
import argparse
import glob
import os
import re
import sys
import warnings
import zipfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from complete_model import data as complete_data  # noqa: E402
from complete_model.vehicle_ahead import inputs_from_positions  # noqa: E402
from datasets import braunschweig, exid, highd, india_drone, levelx_urban, ngsim, pneuma, uah  # noqa: E402
from datasets.cleaning import clean  # noqa: E402
from datasets.past import latest  # noqa: E402
from paths import CLEAN_DIR, RECORDINGS_DIR, SIMULATION_DIR, clean_table  # noqa: E402

COLUMNS = ["source", "vid", "group", "label", "environment", "scenario", "t", "speed_kmh", "accel", "gap_m", "wave_m",
           "leader", "density", "speed_limit_kmh", "traffic_kmh", "lane", "direction"]
# posted speed limits (km/h); the NGSIM and pNEUMA files do not hold them
NGSIM_LIMIT = {"us-101": 104.6, "i-80": 104.6, "lankershim": 56.3}
NGSIM_MINUTES = {"us-101": 5, "i-80": 15, "lankershim": None}           # minutes used for fitting and testing
NGSIM_LANES = {"us-101": 5, "i-80": 6, "lankershim": 3}
ATHENS_LIMIT = 50.0
# limits of the simulated roads by a part of the edge name; -1: no limit
EDGE_LIMIT = {"hw": 120.0, "main": 100.0, "acc": 100.0, "ramp": 80.0, "r_": 30.0, "_in": 50.0, "_out": 50.0,
              "abl": 120.0, "abf": -1.0, "b_": 50.0, "ia": 50.0}
ROAD_CLASS = {"highway": "highway", "jam": "highway", "merge": "highway", "weather": "weather", "urban": "urban",
              "roundabout": "urban", "autobahn": "highway", "beirut": "urban", "india": "urban", "indiajn": "urban"}


def recording(*parts):
    path = os.path.join(RECORDINGS_DIR, *parts)
    if not glob.glob(path):
        raise FileNotFoundError(path)
    return path


def traffic_speed(d, place):
    """mean speed of the other vehicles at the same place and second; missing for a vehicle on its own"""
    speed = d.groupby([place, d["t"].round()])["speed_kmh"]
    total, count = speed.transform("sum"), speed.transform("count")
    return ((total - d["speed_kmh"]) / (count - 1)).where(count > 1)


# UAH DriveSet

def map_limit(trip, t):
    """speed limit of the OpenStreetMap way at every second; missing where unknown or older than 5 s"""
    path = os.path.join(trip["path"], "PROC_OPENSTREETMAP_DATA.txt")
    limit = np.full(len(t), np.nan)
    if os.path.exists(path):
        ways = pd.read_csv(path, sep=r"\s+", header=None)
        ways = ways[ways[1] > 0]
        if len(ways):
            when, value = ways[0].to_numpy(), ways[1].to_numpy()
            i, known = latest(when, t, 5.0)
            limit = np.where(known, value[i], np.nan)
    return limit


def build_uah():
    parts = []
    for trip in uah.find_trips(recording("uah")):
        d = uah.load_trip(trip)
        parts.append(d.assign(vid=trip["trip"], group=trip["driver"], label=trip["behavior"],
                              environment=trip["environment"], scenario=trip["road"], traffic_kmh=np.nan,
                              speed_limit_kmh=map_limit(trip, d["t"].to_numpy())))
    return pd.concat(parts, ignore_index=True), "uah"


# simulated drivers

def edge_limit(edge):
    for part, limit in EDGE_LIMIT.items():
        if part in str(edge) and not str(edge).startswith(":"):
            return limit
    return np.nan


def build_simulated(folder):
    def build():
        parts = []
        for path in sorted(glob.glob(os.path.join(recording_of_simulation(folder), "*_s*.per_second.csv.gz"))):
            d = pd.read_csv(path)
            parts.append(d.assign(vid=os.path.basename(path).split(".")[0] + "/" + d["vehicle_id"].astype(str)))
        d = pd.concat(parts, ignore_index=True)
        run = d["vid"].str.split("/").str[0]
        name = run.str.extract(r"(?P<road>[a-z0-9]+)_(?P<density>[a-z]+)_s(?P<seed>\d+)")
        limit = d["edge"].map({e: edge_limit(e) for e in d["edge"].unique()})
        limit = limit.groupby(d["vid"]).ffill()                          # edges inside a junction
        d = d.assign(group=name["seed"].astype(int), scenario=name["road"] + "_" + name["density"],
                     environment=name["road"].map(ROAD_CLASS), speed_limit_kmh=limit.where(limit > 0))
        return d.assign(traffic_kmh=traffic_speed(d, run)), "simulated"
    return build


def recording_of_simulation(folder):
    path = os.path.join(SIMULATION_DIR, folder)
    if not os.path.isdir(path):
        raise FileNotFoundError(path)
    return path


# NGSIM

def ngsim_table(raw, site, centres=None):
    """one row per vehicle and second, with the density in vehicles per km and lane within 100 m"""
    arterial = site not in ngsim.FREEWAYS
    d = ngsim.per_second(ngsim.trajectories(raw, planar=arterial, centres=centres))
    if arterial:                             # through traffic between the junctions
        d = d[(d["Int_ID"] == 0) & (d["Movement"] == 1) & d["Direction"].isin([2, 4])]
    density, position = np.zeros(len(d)), d["pos"].to_numpy()
    for i in d.groupby(["t", "Direction"] if arterial else ["t"]).indices.values():
        p = np.sort(position[i])
        density[i] = (np.searchsorted(p, position[i] + 100.0, side="right")
                      - np.searchsorted(p, position[i] - 100.0, side="left") - 1)
    return d.assign(vid=d["vehicle_id"], density=density / 0.2 / NGSIM_LANES[site], label="unlabelled", scenario=site,
                    environment="urban" if arterial else "highway", speed_limit_kmh=NGSIM_LIMIT[site])


def build_ngsim(site):
    def build():
        d = ngsim_table(ngsim.read_raw(recording("ngsim.csv"), site, NGSIM_MINUTES[site]), site)
        d = d.assign(group=site)
        return d.assign(traffic_kmh=traffic_speed(d, d["group"])), "ngsim"
    return build


def build_ngsim_later(site):
    """the minutes after the ones used for fitting (US 101 from 07:55 to 08:35, I 80 from 17:00 to 17:30), without the
    vehicles that were already seen; every recording period is measured on its own. The lane centres are those of the
    earlier minutes"""
    def build():
        raw = ngsim.read_raw(recording("ngsim.csv"), site)
        start = raw["Global_Time"].min() + NGSIM_MINUTES[site] * 60_000
        earlier = raw[raw["Global_Time"] <= start]
        seen, centres = earlier["Vehicle_ID"].unique(), ngsim.lane_centres(earlier)
        raw = raw[raw["Global_Time"] > start]
        parts = []
        for k, period in raw.groupby(raw["Vehicle_ID"] // 100_000):
            period = period.assign(t=(period["Global_Time"] - period["Global_Time"].min()) / 1000.0)
            d = ngsim_table(period, site, centres).assign(group=k)
            parts.append(d.assign(traffic_kmh=traffic_speed(d, d["group"])))
        d = pd.concat(parts, ignore_index=True)
        return d[~d["vid"].isin(seen)], "ngsim"
    return build


# drone recordings

def drone_table(d, recordings, name, environment):
    d = d.assign(vid=d["vehicle_id"], group=recordings, label="unlabelled", environment=environment, scenario=name)
    return d.assign(traffic_kmh=traffic_speed(d, d["group"]))


def build_pneuma():
    parts = []
    for path in sorted(glob.glob(recording("pneuma", "*_d*_*.csv"))):
        d = pneuma.per_second(pneuma.read_raw(path))
        drone = int(re.search(r"_d(\d+)_", os.path.basename(path)).group(1))
        parts.append(d.assign(vehicle_id=drone * 100_000 + d["vehicle_id"], drone=drone))
    d = pd.concat(parts, ignore_index=True)
    d = d[d["type"].isin(pneuma.SCORED)]
    d = drone_table(d, d["drone"], "pneuma", "urban")
    return d.assign(density=d["density_50m"], speed_limit_kmh=ATHENS_LIMIT), "pneuma"


def build_levelx(name, loader, environment):
    def build():
        folder = recording(name)
        d = pd.concat([loader.per_second(folder, r) for r in loader.recordings(folder)], ignore_index=True)
        d = drone_table(d, d["recording"].astype(int).astype(str), name, environment)
        return d.assign(density=d.get("density_50m", np.nan)), name
    return build


def build_india():
    parts = [india_drone.per_second(f, os.path.basename(f).split(".")[0]) for f in sorted(glob.glob(recording("india", "*.csv")))]
    return pd.concat(parts, ignore_index=True), None


def build_braunschweig():
    with zipfile.ZipFile(recording("braunschweig.zip")) as recordings:
        d = braunschweig.per_second(recordings)
    return d.assign(traffic_kmh=traffic_speed(d, d["scenario"])), "inD"


# the vehicle ahead, measured from positions

def ahead(name):
    """inputs of the vehicle ahead for every second on which a vehicle of this source is judged"""
    first = complete_data.judged_half(complete_data.read_recording(name))[["vid", "t", "k", "speed_kmh"]]
    parts = []
    if name == "round":
        folder = recording("rounD")
        for r in levelx_urban.recordings(folder):
            parts.append(inputs_from_positions(levelx_urban.positions(folder, r), first, roundabout=True))
    else:
        for path in sorted(glob.glob(recording("india", "*.csv"))):
            positions = india_drone.positions(path, os.path.basename(path).split(".")[0])
            parts.append(inputs_from_positions(positions, first, roundabout=False))
    return pd.concat(parts, ignore_index=True)


SOURCES = {
    "uah": build_uah,
    "planted": build_simulated("us"), "planted_de": build_simulated("germany"), "planted_in": build_simulated("india"),
    "planted_lb": build_simulated("lebanon"), "planted_fresh": build_simulated("fresh"),
    "planted_unseen": build_simulated("unseen"),
    "ngsim_us_101": build_ngsim("us-101"), "ngsim_i_80": build_ngsim("i-80"), "ngsim_lankershim": build_ngsim("lankershim"),
    "ngsim_us_101_later": build_ngsim_later("us-101"), "ngsim_i_80_later": build_ngsim_later("i-80"),
    "pneuma": build_pneuma,
    "highd": build_levelx("highD", highd, "highway"), "exid": build_levelx("exiD", exid, "highway"),
    "ind": build_levelx("inD", levelx_urban, "urban"), "round": build_levelx("rounD", levelx_urban, "urban"),
    "india_drone": build_india, "braunschweig": build_braunschweig,
}


def main(only):
    os.makedirs(CLEAN_DIR, exist_ok=True)
    for name, build in SOURCES.items():
        if only and name not in only:
            continue
        try:
            d, rules = build()
        except FileNotFoundError as missing:
            print(f"{name}: skipped, {missing} not found", flush=True)
            continue
        if rules:                            # the loader of the Indian recordings applies its own rules
            d, log = clean(d, rules)
            print(f"{name}: " + ", ".join(f"{k} {v}" for k, v in log.items()), flush=True)
            d = d.assign(source=name).reindex(columns=COLUMNS)
        d.to_csv(clean_table(name), index=False)
        if name in complete_data.POSITIONS:
            ahead(name).to_csv(clean_table("ahead_" + name), index=False)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    p = argparse.ArgumentParser(description="cleaned tables with one row per vehicle and second")
    p.add_argument("--only", default="", help="comma separated names of the output tables")
    main([s.strip() for s in p.parse_args().only.split(",") if s.strip()])
