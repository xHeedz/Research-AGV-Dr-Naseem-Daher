"""
Trains the PPO agents of Section VII.

    python scripts/train_agents.py [--workers 4]

One agent for all roads and one per UAH driver, trained without that driver, each with three random seeds. Training uses
only the fitting cars of complete_model/data.py. The agents read the model with its first 19 inputs, because they were
not trained again after the three inputs of the vehicle ahead were added.
Writes models/agents/<all or driver>_<seed>.zip.
"""
import argparse
import os
import sys
import time
import warnings
from multiprocessing import get_context

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from complete_model import agent, data, fit  # noqa: E402
from complete_model.inputs import AGENT_STATE  # noqa: E402
from paths import AGENT_DIR  # noqa: E402

SEEDS, MOST_CARS, LEAST_BREAKERS = range(3), 3000, 25
PLACES = {}


def cross_fitted_odds(name):
    """log odds of the fitting cars, each from weights fitted without its own fold (UAH: without its own driver)"""
    place, simulated = PLACES[name], simulated_us(PLACES)
    cars = place["fit"]
    y = cars["aggressive"]
    if place["kind"] == "uah":
        fold = np.searchsorted(np.unique(cars["group"]), cars["group"])
    else:
        fold, random = np.empty(len(y), int), np.random.default_rng(0)
        for c in (False, True):
            i = np.flatnonzero(y == c)
            fold[i] = random.permutation(len(i)) % 2
    odds = np.zeros(cars["inputs"].shape[:2])
    for k in np.unique(fold):
        out = fold == k
        w = fit.fit_every_length(simulated, data.take(cars, ~out), AGENT_STATE, keep_leavers=False)
        odds[out] = fit.log_odds_over_time(w, cars["inputs"][out], AGENT_STATE)
    return name, odds


def simulated_us(places):
    """fitting cars of the seven US settings"""
    us = [p["fit"] for p in places.values() if p["country"] == "US"]
    return data.join([{k: v for k, v in c.items() if k != "group"} for c in us])


def pad(x):
    x = x[:, :agent.LAST]
    return np.concatenate([x, np.zeros((len(x), agent.LAST - x.shape[1]) + x.shape[2:], x.dtype)], 1)


def training_cars(names, odds):
    """cars of all places in one table; every class and every place is drawn with the same chance"""
    parts, pools, start, random = [], ([], []), 0, np.random.default_rng(0)
    for name in names:
        cars = PLACES[name]["fit"]
        i = np.arange(len(cars["aggressive"]))
        if len(i) > MOST_CARS:
            i = np.sort(random.choice(i, MOST_CARS, False))
        y = cars["aggressive"][i]
        if y.sum() < LEAST_BREAKERS:
            continue
        parts.append((pad(odds[name][i]), pad(cars["inputs"][i][..., AGENT_STATE]), pad(cars["danger"][i]), y,
                      cars["seconds"][i], cars["highway"][i]))
        for k in (0, 1):
            pools[k].append(start + np.flatnonzero(y == k))
        start += len(i)
    return agent.Recordings(*[np.concatenate(x) for x in zip(*parts)], pools=pools)


def train(job):
    driver, seed, odds = job
    names = [n for n in PLACES if PLACES[n]["kind"] != "uah"] + ([f"uah_{driver}"] if driver != "all" else [])
    agent.train(training_cars(names, odds), seed).save(os.path.join(AGENT_DIR, f"{driver}_{seed}"))
    return driver, seed


def main(workers):
    begin = time.time()
    PLACES.update(data.simulated_places(unseen=False))
    PLACES.update({n: data.recorded_place(n) for n in data.RECORDINGS})
    PLACES.update(data.uah_places())
    os.makedirs(AGENT_DIR, exist_ok=True)
    drivers = ["all"] + [n[4:] for n in PLACES if PLACES[n]["kind"] == "uah"]
    with get_context("fork").Pool(workers) as pool:
        odds = dict(pool.imap_unordered(cross_fitted_odds, list(PLACES)))
        print(f"model fitted, {time.time() - begin:.0f} s", flush=True)
        for driver, seed in pool.imap_unordered(train, [(d, s, odds) for d in drivers for s in SEEDS]):
            print(f"agent {driver}, seed {seed}: {time.time() - begin:.0f} s", flush=True)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    p = argparse.ArgumentParser(description="train the agents that decide how long to watch")
    p.add_argument("--workers", type=int, default=4)
    main(p.parse_args().workers)
