"""the agent that reads AI_opt(n): nothing before the first watched second may enter, and braking must add points"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from model.final_index import aggressiveness_index  # noqa: E402

pytest.importorskip("stable_baselines3")
import ppo_ai_opt as pa  # noqa: E402


def trip(seed, past=None, T=120, driver="D1"):
    X = np.random.default_rng(seed).random((T, 13))
    if past is not None:
        X[:40] = past
    z = np.zeros((1, 13))
    return {"trip": "x", "driver": driver, "y": True, "road": 1.0, "T": T, "sum": np.r_[z, np.cumsum(X, 0)],
            "n": np.r_[z, np.cumsum(np.ones_like(X), 0)], "danger": X[:, 0]}


def test_the_past_of_the_trip_does_not_enter():
    seen = []
    for past in (0.0, 1.0):                                        # two trips that differ only before second 40
        env = pa.Env([trip(1, past)], {"D1": lambda m, n: float(m.sum())}, 30, 0.002)
        obs = [env.reset(options={"i": 0, "a": 40})[0]] + [env.step(1)[0] for _ in range(3)]
        seen.append(np.array(obs))
    assert seen[0] == pytest.approx(seen[1], abs=1e-5)


def test_the_agent_reads_ai_opt_of_the_watched_seconds():
    s = trip(2)
    X = np.diff(s["sum"], axis=0)
    assert pa.seen(s, 10, 25) == pytest.approx(X[10:35].mean(0)[pa.COLS])


def test_braking_adds_as_many_points_as_speeding_up():
    score = [aggressiveness_index(0.7, min(abs(a) / 5, 1), 0.2, 0.1) for a in (-3.0, 0.0, 3.0)]
    assert score[0] == score[2] == pytest.approx(score[1] + 9.0)   # 15 points x 3 / 5


def test_signed_acceleration_only_knows_the_first_and_the_last_speed():
    v = np.r_[25.0, 25 + np.random.default_rng(0).normal(0, 3, 59), 25.0]       # wild, but back to the same speed
    a = np.diff(v)
    assert a.mean() == pytest.approx(0, abs=1e-12) and np.abs(a).mean() > 2


def test_the_final_agent_answers_after_5_to_60_seconds():
    e = pa.pd.DataFrame({"H": 60, "cost": 0.0005, "label": [True, True, False], "seconds": [1, 5, 60], "ai_opt": [1.0, 2.0, -1.0],
                         "ai_opt_5": [-0.3, 2.0, 0.7]})
    f = pa.final_rule(e)
    assert f["seconds"].tolist() == [5, 5, 60]
    assert f["label"].tolist() == [False, True, False]             # only the label given after 1 s is replaced by AI_opt(5)
