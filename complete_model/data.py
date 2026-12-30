"""
Cars for the complete model, from the cleaned per second tables in data/clean/ (scripts/build_clean_tables.py).

A set of cars is a dictionary of arrays with one entry per car: inputs (cars, seconds, 22), danger (cars, seconds),
seconds, aggressive, highway and group (seed, recording or driver). `aggressive` is the planted type in simulation, the
instruction in the UAH DriveSet, and "breaks the rule in the second half of the track" in unlabelled traffic.

A place is a dictionary with the cars that may be used for fitting ("fit") and the cars that are only tested ("test").
"""

import numpy as np
import pandas as pd

from complete_model.inputs import relative, watch
from paths import clean_table

SIMULATED = {"planted": "US", "planted_de": "Germany", "planted_in": "India", "planted_lb": "Lebanon"}
UNSEEN = "planted_unseen"                    # seeds 40 to 44 of all eleven roads
FIT_SEEDS, UNSEEN_SEEDS = range(5), range(40, 45)
RECORDINGS = ["highd", "exid", "ngsim_us_101", "ngsim_i_80", "ngsim_lankershim", "pneuma", "ind", "round", "india_drone"]
POSITIONS = ("round", "india_drone")         # the vehicle ahead is measured from positions
LATER = {"ngsim_us_101_later": "ngsim_us_101", "ngsim_i_80_later": "ngsim_i_80"}      # tested with the weights of ...
MOVING_KMH, LONGEST = 5, 120
HEADWAY_S, OVER_LIMIT = 0.9, 1.2             # the rule: headway below 0.9 s or speed 20% above the limit
NAMES = {                                    # names used in the result tables
    "highway_low": "highway, light traffic", "highway_medium": "highway, medium traffic", "jam_jam": "highway, jam",
    "merge_medium": "merge", "roundabout_medium": "roundabout", "urban_medium": "city", "weather_medium": "bad weather",
    "autobahn_medium": "German autobahn", "india_medium": "Indian arterial", "indiajn_medium": "Indian junction",
    "beirut_dense": "Beirut style city", "uah": "UAH drivers", "highd": "highD", "exid": "exiD", "ind": "inD", "round": "rounD",
    "india_drone": "Delhi and Noida", "ngsim_us_101": "US 101", "ngsim_i_80": "I 80",
    "ngsim_us_101_later": "US 101, later minutes",
    "ngsim_i_80_later": "I 80, later minutes", "ngsim_lankershim": "Lankershim", "pneuma": "Athens",
    **{f"uah_D{k}": f"UAH without driver D{k}" for k in range(1, 7)},
}
COLUMNS = ["vid", "group", "label", "environment", "scenario", "t", "speed_kmh", "accel", "gap_m", "wave_m", "leader",
           "traffic_kmh", "speed_limit_kmh"]


def take(cars, which):
    return {k: v[which] for k, v in cars.items()}


def join(sets):
    return {k: np.concatenate([s[k] for s in sets]) for k in sets[0]}


# simulated drivers

def simulated_cars(name, seeds):
    """cars of known type seen for at least 30 s, inputs not yet relative; adds road and place (road and class)"""
    parts = []
    for d in pd.read_csv(clean_table(name), usecols=COLUMNS, chunksize=2_000_000):
        parts.append(d[d["label"].isin(["aggressive", "normal", "conservative"]) & d["group"].isin(seeds)
                       & (d["speed_kmh"] >= MOVING_KMH)])
    d = pd.concat(parts).sort_values(["vid", "t"])
    d = d[d.groupby("vid").cumcount() < LONGEST]
    d = d[d.groupby("vid")["vid"].transform("size") >= 30]
    w = watch(d, LONGEST)
    car = d.groupby("vid")[["label", "scenario", "group"]].first().reindex(w.vid)
    road = car["scenario"].to_numpy().astype(str)
    kind = [v.split("/")[-1].split("_")[1] if r.startswith("india") else "car" for v, r in zip(w.vid, road)]
    return dict(inputs=w.inputs, danger=w.danger, seconds=np.minimum(w.seconds, LONGEST), highway=w.highway,
                aggressive=(car["label"] == "aggressive").to_numpy(), group=car["group"].to_numpy(), road=road,
                place=np.array([f"{r}|{k}" for r, k in zip(road, kind)]))


def simulated_places(unseen=True):
    """road -> fit (seeds 0 to 4) and test (seeds 40 to 44), relative to the unlabelled cars of seeds 0 to 4"""
    new = simulated_cars(UNSEEN, UNSEEN_SEEDS) if unseen else None
    out = {}
    for name, country in SIMULATED.items():
        known = simulated_cars(name, FIT_SEEDS)
        for road in np.unique(known["road"]):
            cars = take(known, known["road"] == road)
            if unseen:
                cars = join([cars, take(new, new["road"] == road)])
            reference = np.isin(cars["group"], FIT_SEEDS)
            cars["inputs"] = relative(cars["inputs"], cars["seconds"], cars["place"], reference)
            keep = {k: v for k, v in cars.items() if k not in ("road", "place")}
            out[road] = dict(kind="simulated", country=country, fit=take(keep, reference), test=take(keep, ~reference))
    return out


# UAH DriveSet

def uah_places():
    """
    driver -> fit (the five other drivers) and test (this driver), relative to the five others.
    Every trip is cut into pieces of two minutes.
    """
    d = pd.read_csv(clean_table("uah"))
    d = d[d["label"].isin(["aggressive", "normal"]) & (d["speed_kmh"] >= MOVING_KMH)].assign(traffic_kmh=np.nan)
    d["vid"] = d["vid"] + "@" + (d["t"] // 120).astype(int).astype(str)
    d = d[d.groupby("vid")["vid"].transform("size") >= 30]
    w = watch(d, LONGEST)
    car = d.groupby("vid")[["label", "scenario", "group"]].first().reindex(w.vid)
    road = car["scenario"].to_numpy().astype(str)
    cars = dict(inputs=w.inputs, danger=w.danger,
                seconds=np.minimum(w.seconds, LONGEST), highway=w.highway,
                aggressive=(car["label"] == "aggressive").to_numpy(), group=car["group"].to_numpy().astype(str))
    out = {}
    for v in np.unique(cars["group"]):
        others = cars["group"] != v
        local = {**cars, "inputs": relative(w.inputs, w.seconds, road, others, least=20)}
        out[f"uah_{v}"] = dict(kind="uah", country="UAH", fit=take(local, others), test=take(local, ~others))
    return out


# traffic without labels

def halves(d):
    """moving seconds of vehicles with at least 10 of them, with k (second) and n (number of seconds) per vehicle"""
    d = d[d["speed_kmh"] >= MOVING_KMH].sort_values(["vid", "t"])
    k = d.groupby("vid").cumcount()
    n = k.groupby(d["vid"]).transform("size")
    d = d.assign(k=k, n=n)[n >= 10]
    return d.assign(vid=d["vid"].astype(str))


def breaks_rule(d):
    """seconds in which the rule is broken"""
    headway = (d["gap_m"] / np.maximum(d["speed_kmh"] / 3.6, 0.5)).where(d["gap_m"] > 0)
    return (headway < HEADWAY_S) | (d["speed_kmh"] >= OVER_LIMIT * d["speed_limit_kmh"])


def judged_half(d):
    """the seconds on which vehicles are judged"""
    d = halves(d)
    return d[d["k"] < d["n"] // 2]


def recorded_cars(d, nearest=None):
    """cars judged on the first half of their track and checked on the second, inputs not yet relative; adds place (class)"""
    d = halves(d)
    first = d["k"] < d["n"] // 2
    later = breaks_rule(d)[~first].groupby(d["vid"][~first]).mean() >= 0.5
    seen = d[first]
    longest = int(min(LONGEST, seen.groupby("vid").size().max()))
    w = watch(seen, longest, nearest)
    car = d.groupby("vid").first().reindex(w.vid)
    kind = car["vclass"].to_numpy().astype(str) if "vclass" in car else np.full(len(car), "car")
    return dict(inputs=w.inputs, danger=w.danger, seconds=np.minimum(w.seconds, longest), highway=w.highway, place=kind,
                aggressive=later.reindex(w.vid).to_numpy().astype(bool), group=car["group"].to_numpy().astype(str))


def fitting_half(name, group):
    """recordings used for fitting; the others are only tested. Fixed before any model was fitted"""
    u = np.unique(group)
    if name == "pneuma":                     # drones 1 to 9 for fitting, drone 10 for testing
        return group == "0"
    if name == "india_drone":
        return np.isin(group, ["DEL_4", "NDA_1"])
    order = np.random.default_rng(27).permutation(len(u))
    return np.isin(group, u[order[:len(u) // 2]])


def read_recording(name):
    d = pd.read_csv(clean_table(name))
    if name == "india_drone":
        d = d[d["vclass"] != "other"]
    if name == "braunschweig":               # quarters of an hour as text of two digits, 00 to 95
        d["group"] = d["group"].map("{:02d}".format)
    if name == "pneuma":
        d["group"] = (d["vid"].astype(int) // 1_000_000).astype(str)
    if name.startswith("ngsim"):             # one recording: ten groups in the order of appearance
        d["group"] = -1
        moving = d["speed_kmh"] >= MOVING_KMH
        rank = d.loc[moving, "vid"].astype(int).rank(method="dense", pct=True)
        d.loc[moving, "group"] = (rank * 10).clip(upper=9.99).astype(int)
    return d


def nearest_vehicles(name):
    """inputs of the vehicle ahead measured from positions (scripts/build_clean_tables.py)"""
    return pd.read_csv(clean_table("ahead_" + name), dtype={"vid": str}) if name in POSITIONS else None


def _relative_to(cars, reference):
    cars = {**cars, "inputs": relative(cars["inputs"], cars["seconds"], cars["place"], reference)}
    return {k: v for k, v in cars.items() if k != "place"}


def recorded_place(name):
    """fit and test cars, relative to the unlabelled fitting cars"""
    cars = recorded_cars(read_recording(name), nearest_vehicles(name))
    fit = fitting_half(name, cars["group"])
    cars = _relative_to(cars, fit)
    return dict(kind="recorded", country="", fit=take(cars, fit), test=take(cars, ~fit))


def later_ngsim(name):
    """minutes of US 101 and I 80 after the ones used for fitting: test cars only, relative to the fitting cars"""
    known = recorded_cars(read_recording(LATER[name]))
    known = take(known, fitting_half(LATER[name], known["group"]))
    new = recorded_cars(pd.read_csv(clean_table(name)).assign(group="later"))
    longest = max(c["inputs"].shape[1] for c in (known, new))
    cars = join([_longer(known, longest), _longer(new, longest)])
    reference = cars["group"] != "later"
    return take(_relative_to(cars, reference), ~reference)


def _longer(cars, seconds):
    """the same cars with empty seconds added at the end"""
    more = {}
    for k in ("inputs", "danger"):
        x = cars[k]
        more[k] = np.concatenate([x, np.zeros((len(x), seconds - x.shape[1]) + x.shape[2:], x.dtype)], 1)
    return {**cars, **more}
