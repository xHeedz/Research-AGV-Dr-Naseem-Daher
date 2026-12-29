"""
The transfer model (Section VI.B): the four terms of the index and three cues that need neither a speed limit nor a lane,
one row per car. Its inputs are the mean terms and

    r     mean excess of speed over the surrounding traffic, as a share of the speed of that traffic
    h     share of following time below 1 s headway
    a90   value of |acceleration| that a tenth of the seconds exceeds
"""
import numpy as np
import pandas as pd

from complete_model.fit import logistic_fit
from model.final_index import ALPHA, closeness, index_score
from paths import clean_table

INPUTS = ["speed", "acceleration", "closeness", "lane offset", "r", "h", "a90"]
FIT, CHOICE, FINAL = range(0, 5), range(5, 7), range(15, 20)       # seeds
COLUMNS = ["vid", "group", "label", "environment", "scenario", "t", "speed_kmh", "accel", "gap_m", "wave_m", "traffic_kmh"]
LONGEST, SHORTEST = 120, 30                  # moving seconds of a car that are used and needed


def country(road):
    return "Germany" if road.startswith("autobahn") else "India" if road.startswith("india") else "US"


def cars_of(d):
    """seven inputs of every car over its first two minutes of movement, with road, class, group and aggressive"""
    d = d[d["speed_kmh"] >= 5].sort_values(["vid", "t"])
    d = d[d.groupby("vid").cumcount() < LONGEST]
    v, gap = d["speed_kmh"].to_numpy(float) / 3.6, d["gap_m"].to_numpy(float)
    headway = np.where(gap > 0, gap / v, np.nan)
    near = np.where(np.isnan(gap), np.nan, closeness(np.where(gap > 0, gap, 1e9), v, d["environment"].map(ALPHA).fillna(0.5)))
    excess = ((d["speed_kmh"] - d["traffic_kmh"]) / np.maximum(d["traffic_kmh"], 10)).clip(0, 1)
    x = pd.DataFrame({"speed": np.minimum(d["speed_kmh"] / 150, 1) ** 2, "acceleration": np.minimum(d["accel"].abs() / 5, 1),
                      "closeness": near, "lane offset": np.minimum(d["wave_m"].abs() / 1.5, 1), "r": excess,
                      "h": np.where(headway < 3, (headway < 1) * 1.0, np.nan)}, index=d.index)
    by = d["vid"]
    cars = x.groupby(by).mean()
    cars["h"] = cars["h"].fillna(0.0)
    cars["a90"] = d["accel"].abs().groupby(by).quantile(0.9)
    cars = cars.join(d.groupby("vid").agg(seconds=("t", "size"), group=("group", "first"), label=("label", "first"),
                                          road=("scenario", "first")))
    cars = cars[cars["seconds"] >= SHORTEST]
    cars["class"] = [v.split("/")[-1].split("_")[1] if r.startswith("india") else "car" for v, r in zip(cars.index, cars["road"])]
    cars["index"] = index_score(cars[INPUTS[:4]].to_numpy())
    cars["aggressive"] = cars["label"] == "aggressive"
    return cars


def simulated_cars():
    parts = []
    for name in ("planted", "planted_de", "planted_in", "planted_fresh"):
        d = pd.read_csv(clean_table(name), usecols=COLUMNS)
        parts.append(cars_of(d[d["label"].isin(["aggressive", "normal", "conservative"])]))
    cars = pd.concat(parts)
    return cars.assign(country=cars["road"].map(country))


def uah_pieces():
    """UAH trips cut into pieces of two minutes; aggressive is the instruction given to the driver"""
    d = pd.read_csv(clean_table("uah"))
    d = d[d["label"].isin(["aggressive", "normal"])]
    return cars_of(d.assign(vid=d["vid"] + "@" + (d["t"] // 120).astype(int).astype(str), scenario="uah_" + d["scenario"]))


def relative(cars, reference):
    """inputs and index as distances from the local median in units of the local interquartile range"""
    names = INPUTS + ["index"]
    place = cars["road"] + "|" + cars["class"]
    local = cars[reference].groupby(place[reference])[names]
    median, spread = local.median(), local.quantile(0.75) - local.quantile(0.25)
    spread = spread.where(spread > 0, local.std()).replace(0, np.nan)
    x = (cars[names] - median.loc[place].to_numpy()) / spread.loc[place].to_numpy()
    return x.fillna(0).clip(-10, 10)


def fit(x, aggressive, source=None, l2=1e-2):
    """intercept and weights; both classes carry the same weight and so does every source (country)"""
    y = np.asarray(aggressive, bool)
    weight = np.where(y, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
    if source is not None:
        share = 1.0 / pd.Series(source).map(pd.Series(source).value_counts()).to_numpy()
        weight = weight * share / share.mean()
    return logistic_fit(np.asarray(x, float), y.astype(int), weight, l2)


def log_odds(weights, x):
    return weights[0] + np.asarray(x, float) @ weights[1:]
