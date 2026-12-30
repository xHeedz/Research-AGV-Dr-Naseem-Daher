"""
Tables IV and V of the paper: the complete model, the two earlier models fitted in the same way, and the PPO agent.

    python scripts/evaluate_complete_model.py              # simulated drivers, UAH drivers and recorded traffic
    python scripts/evaluate_complete_model.py --only recorded

Every place is fitted on its fitting cars and scored on its test cars. The comparison rules are set on the fitting cars
so that they need the same mean time as the agent there.

Writes results/complete_model.csv: place, model, balanced accuracy (%), mean seconds watched, test cars, share of
aggressive drivers or rule breakers, and the ground truth. results/complete_model_gains.csv: the gain of the complete
model over the two earlier ones with 95% intervals from 2,000 resamplings of cars. results/complete_model_intervals.csv:
inD and rounD, where few cars break the rule, with 95% intervals from 2,000 resamplings of whole recordings.
"""
import argparse
import os
import sys
import warnings
from multiprocessing import get_context

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from stable_baselines3 import PPO

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from complete_model import agent, data, fit  # noqa: E402
from complete_model.inputs import AGENT_STATE, AI_OPT, COMPLETE, TRANSFER  # noqa: E402
from paths import AGENT_DIR, RESULT_DIR  # noqa: E402
from train_agents import SEEDS, simulated_us  # noqa: E402

TRUTH = {"simulated": "planted driver type", "uah": "instruction given to the driver", "recorded": "rule broken later"}
FEW_BREAKERS = ("ind", "round")               # places with an interval from whole recordings
SHARED = {}


def folds(place):
    """test parts of the cross fitting: one driver (UAH) or up to five groups of recordings"""
    cars = place["fit"]
    y, group = cars["aggressive"], cars["group"]
    if place["kind"] == "uah":
        return [np.flatnonzero(group == u) for u in np.unique(group)]
    k = min(5, len(np.unique(group)))
    if k < 3:                                # too few recordings: split by car
        k, group = 5, np.arange(len(y))
    return [test for _, test in StratifiedGroupKFold(k, shuffle=True, random_state=0).split(y, y, group)]


def recordings(odds, cars):
    return agent.Recordings(odds, cars["inputs"][..., AGENT_STATE], cars["danger"], cars["aggressive"], cars["seconds"],
                            cars["highway"])


def score(job):
    """all models on the test cars of one place; one row per car, model and agent seed"""
    name, test, place = job
    simulated, local, y = SHARED["us"], place["fit"], test["aggressive"]
    rows = []

    def add(model, seed, label, seconds):
        rows.append(pd.DataFrame({"place": "uah" if place["kind"] == "uah" else name, "kind": place["kind"], "model": model,
                                  "seed": seed, "group": test["group"], "aggressive": y, "label": label,
                                  "seconds": np.asarray(seconds, float)}))

    models = [("AI_opt", AI_OPT), ("transfer", TRANSFER), ("complete", COMPLETE)]
    if name in data.LATER:                   # Section VI.G: the version before the inputs of the vehicle ahead
        models.append(("complete, first 19 inputs", AGENT_STATE))
    for model, columns in models:
        w = fit.fit_complete(simulated, local, columns)
        add(model, 0, fit.log_odds(w, fit.last_second(test), columns) > 0, test["seconds"])

    odds_fit = np.zeros(local["inputs"].shape[:2])
    for out in folds(place):
        keep = np.ones(len(odds_fit), bool)
        keep[out] = False
        w = fit.fit_every_length(simulated, data.take(local, keep), COMPLETE)
        odds_fit[out] = fit.log_odds_over_time(w, local["inputs"][out], COMPLETE)
    w = fit.fit_every_length(simulated, local, COMPLETE)
    seen = recordings(odds_fit, local)
    new = recordings(fit.log_odds_over_time(w, test["inputs"], COMPLETE), test)

    times, who = [], name[4:] if place["kind"] == "uah" else "all"
    for seed in SEEDS:
        a = PPO.load(os.path.join(AGENT_DIR, f"{who}_{seed}"), device="cpu")
        add("agent", seed, *agent.play(a, new))
        times.append(agent.play(a, seen)[1].mean())
    target = np.mean(times)
    limit = min(np.arange(0.05, 6.1, 0.05), key=lambda h: abs(agent.simple_limit(seen, h)[1].mean() - target))
    add("simple limit", 0, *agent.simple_limit(new, limit))
    n = min(range(agent.FIRST, agent.LAST + 1), key=lambda q: abs(np.minimum(q, seen.seconds).mean() - target))
    add("fixed time", 0, *agent.fixed_time(new, n))
    add("complete, one minute", 0, *agent.fixed_time(new, agent.LAST))
    return pd.concat(rows)


def summary(cars):
    rows = []
    for (kind, place, model), c in cars.groupby(["kind", "place", "model"], sort=False):
        ba = [fit.balanced_accuracy(s["label"], s["aggressive"]) for _, s in c.groupby("seed")]
        rows.append({"place": data.NAMES[place], "model": model, "balanced_accuracy": np.mean(ba), "seconds": c["seconds"].mean(),
                     "cars": len(c) // c["seed"].nunique(), "aggressive_share": c["aggressive"].mean(),
                     "ground_truth": TRUTH[kind]})
    return pd.DataFrame(rows)


def gain(cars, model, places):
    """mean gain of the complete model over another one, in points, with its 95% interval"""
    total, drawn, random = 0, 0, np.random.default_rng(0)
    for p in places:
        a, b = (cars[(cars["place"] == p) & (cars["model"] == m)] for m in ("complete", model))
        y = a["aggressive"].to_numpy()
        better = (a["label"].to_numpy() == y) * 1.0 - (b["label"].to_numpy() == y)
        parts = [better[y == k] for k in (True, False)]
        total += 50 * sum(q.mean() for q in parts) / len(places)
        drawn = drawn + np.array([50 * sum(q[random.integers(len(q), size=len(q))].mean() for q in parts)
                                  for _ in range(2000)]) / len(places)
    names = " and ".join(data.NAMES[p] for p in places) if len(places) < 3 else f"{len(places)} simulated roads"
    return {"against": model, "places": names,
            "gain": total, "low": np.percentile(drawn, 2.5), "high": np.percentile(drawn, 97.5)}


def interval(cars, place, model):
    """balanced accuracy of one model at one place with its 95% interval over whole recordings"""
    runs = [s for _, s in cars[(cars["place"] == place) & (cars["model"] == model)].groupby("seed")]
    group, y = runs[0]["group"].to_numpy(), runs[0]["aggressive"].to_numpy(bool)
    labels = [s["label"].to_numpy(bool) for s in runs]
    members = [np.flatnonzero(group == g) for g in np.unique(group)]
    drawn, random = [], np.random.default_rng(0)
    while len(drawn) < 2000:
        i = np.concatenate([members[k] for k in random.integers(len(members), size=len(members))])
        if 0 < y[i].sum() < len(i):
            drawn.append(np.mean([fit.balanced_accuracy(label[i], y[i]) for label in labels]))
    return {"place": data.NAMES[place], "model": model,
            "balanced_accuracy": np.mean([fit.balanced_accuracy(label, y) for label in labels]),
            "low": np.percentile(drawn, 2.5), "high": np.percentile(drawn, 97.5), "recordings": len(members),
            "cars": len(y), "rule_breakers": int(y.sum())}


def main(only, workers):
    os.makedirs(RESULT_DIR, exist_ok=True)
    places = data.simulated_places(unseen=only in ("", "simulated"))
    SHARED["us"] = simulated_us(places)
    jobs = [(n, p["test"], p) for n, p in places.items()] if only in ("", "simulated") else []
    if only in ("", "uah"):
        jobs += [(n, p["test"], p) for n, p in data.uah_places().items()]
    if only in ("", "recorded"):
        recorded = {n: data.recorded_place(n) for n in data.RECORDINGS}
        jobs += [(n, p["test"], p) for n, p in recorded.items() if n not in data.LATER.values()]
        jobs += [(n, data.later_ngsim(n), recorded[source]) for n, source in data.LATER.items()]
    with get_context("fork").Pool(workers) as pool:
        cars = pd.concat(pool.map(score, jobs, chunksize=1))
    table = summary(cars)
    table.to_csv(os.path.join(RESULT_DIR, f"complete_model{'_' + only if only else ''}.csv"), index=False, float_format="%.4f")
    print(table.pivot_table(index="place", columns="model", values=["balanced_accuracy", "seconds"], sort=False)
          .round(1).to_string())
    groups = [g for g in (list(places), list(data.LATER)) if set(g) <= set(cars["place"])]
    if groups:
        gains = pd.DataFrame([gain(cars, m, g) for g in groups for m in ("AI_opt", "transfer")])
        name = f"complete_model_gains{'_' + only if only else ''}.csv"
        gains.to_csv(os.path.join(RESULT_DIR, name), index=False, float_format="%.4f")
        print(gains.round(1).to_string(index=False))
    few = [p for p in FEW_BREAKERS if p in set(cars["place"])]
    if few:
        intervals = pd.DataFrame([interval(cars, p, m) for p in few for m in ("complete", "agent", "simple limit")])
        name = f"complete_model_intervals{'_' + only if only else ''}.csv"
        intervals.to_csv(os.path.join(RESULT_DIR, name), index=False, float_format="%.4f")
        print(intervals.round(1).to_string(index=False))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    p = argparse.ArgumentParser(description="Tables IV and V of the paper")
    p.add_argument("--only", choices=["simulated", "uah", "recorded"], default="")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    main(a.only, a.workers)
