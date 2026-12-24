"""
What the project says about a driver after n seconds: a vector, not only a score. One definition used by the index, by
the probability model and by the labelling agent.

    index        four signals -> points per signal -> score 0 to 100              (model/final_index.py)
    behaviours   the same seconds -> share of time spent tailgating, speeding, handling the car harshly, weaving
    probability  points + behaviours -> chance that the driver is aggressive       (fitted, scripts/state_vector.py)
    agent        probability + how it moves + time watched -> keep watching or give the label (scripts/ppo_belief.py)

A label can be traced back: label <- probability <- behaviours and points <- seconds. The agent computes its probability
from the same signals plus jerk and sideways acceleration, which the index does not contain, and also sees the running
means and the danger of the last 10 s.

    from model.driver_state import describe, load_model
    state = describe(speed_kmh, accel, gap_m, lane_m, limit_kmh, "highway", load_model())

    tailgating   share of known seconds with a headway under 0.9 s (half of the German "half the speedometer" distance,
                 where the fines start)
    speeding     share of seconds more than 15% over the limit (DriveSafe)
    harsh        share of seconds with |acceleration| over 1.0 m/s2 (99th percentile of all UAH seconds: 1.06)
    weaving      share of seconds with the car's edge on or over the lane marking: offset > (lane width - 1.8 m) / 2,
                 0.62 m for the median UAH lane of 3.04 m
"""
import json
import os
from dataclasses import dataclass, field

import numpy as np

from model.final_index import ALPHA, WEIGHTS, closeness

PARTS = ("speed", "acceleration", "gap", "lane")
BEHAVIOURS = ("tailgating", "speeding", "harsh", "weaving")
HEADWAY_S, OVER, HARSH, EDGE_M = 0.9, 0.15, 1.0, 0.62
MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "state_vector_model.json")


@dataclass
class DriverState:
    score: float                                   # 0 to 100
    points: dict                                   # points each signal adds; they sum to the score
    behaviours: dict                               # share of time, 0 to 1; NaN when the signal was never seen
    known: dict                                    # share of seconds each signal was measured
    seconds: int
    probability: float = float("nan")              # filled by the fitted model
    label: str = "undecided"                       # filled by the agent
    main_cause: str = field(default="")

    def vector(self):
        """points, behaviours and shares of known seconds in a fixed order, 0 where unknown"""
        v = [self.points[k] / 100 for k in PARTS] + [self.behaviours[k] for k in BEHAVIOURS] + [self.known["gap"]]
        return np.nan_to_num(np.array(v, float))


def _share(x):
    x = x[~np.isnan(x)]
    return float(x.mean()) if len(x) else float("nan")


def load_model(path=MODEL):
    """weights of the probability, fitted on all six UAH drivers by scripts/state_vector.py"""
    return json.load(open(path))


def describe(speed_kmh, accel, gap_m, lane_m, limit_kmh, environment="highway", model=None):
    """arrays with one value per watched second (NaN = not measured; gap 0 = known empty road) -> DriverState"""
    v, a, g, y, lim = (np.asarray(x, float) for x in (speed_kmh, accel, gap_m, lane_m, limit_kmh))
    gap = np.where(g == 0, 1e9, g)
    T = np.c_[np.minimum(v / 150, 1) ** 2, np.minimum(np.abs(a) / 5, 1), closeness(gap, v / 3.6, ALPHA.get(environment, 0.5)),
              np.minimum(np.abs(y) / 1.5, 1)]
    k = ~np.isnan(T)
    mean = np.where(k.any(0), np.where(k, T, 0).sum(0) / np.maximum(k.sum(0), 1), np.nan)
    known = ~np.isnan(mean)
    pts = 100 * np.where(known, mean, 0) * WEIGHTS / max((known * WEIGHTS).sum(), 1e-9)
    thw = gap / np.maximum(v / 3.6, 0.5)
    nan = np.isnan
    b = {"tailgating": _share(np.where(nan(thw), np.nan, thw < HEADWAY_S)),
         "speeding": _share(np.where(lim > 0, v > (1 + OVER) * lim, np.nan)),
         "harsh": _share(np.where(nan(a), np.nan, np.abs(a) > HARSH)),
         "weaving": _share(np.where(nan(y), np.nan, np.abs(y) > EDGE_M))}
    points = dict(zip(PARTS, map(float, pts)))
    s = DriverState(score=float(pts.sum()), points=points, behaviours=b, known=dict(zip(PARTS, map(float, k.mean(0)))),
                    seconds=len(v), main_cause=max(points, key=points.get))
    if model is not None:
        s.probability = float(1 / (1 + np.exp(-(model["bias"] + np.dot(model["weights"], s.vector())))))
    return s
