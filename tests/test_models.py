"""The optimised index, the transfer model, the complete model and the agent's rules on small invented examples."""
import numpy as np
import pandas as pd
import pytest

from complete_model import agent, data, fit
from complete_model.inputs import COMPLETE, INPUTS, relative, watch
from complete_model.vehicle_ahead import inputs_from_positions
from model import ai_opt, statistics, transfer


def drive(vid="a", seconds=60, speed=72.0, gap=16.0, accel=0.0):
    return pd.DataFrame({"vid": vid, "group": 0, "label": "normal", "environment": "highway", "scenario": "highway_low",
                         "t": np.arange(seconds, dtype=float), "speed_kmh": speed, "accel": accel, "gap_m": gap, "wave_m": 0.3,
                         "leader": 1.0, "traffic_kmh": 60.0, "speed_limit_kmh": 60.0})


def test_measures():
    y = np.array([True, True, False, False])
    assert statistics.auc([4, 3, 2, 1], y) == 1 and statistics.auc([1, 1, 1, 1], y) == 0.5
    assert statistics.balanced_accuracy([True, False, False, False], y) == 0.75
    assert fit.balanced_accuracy([True, False, False, False], y) == 75


def test_the_22_inputs_of_a_steady_drive():
    # 20 m/s, 16 m behind a vehicle of the same speed: headway 0.8 s, 20% above the limit and the traffic
    w = watch(drive(), longest=60)
    x = dict(zip(INPUTS, w.inputs[0, -1]))
    assert len(INPUTS) == 22 and w.inputs.shape == (1, 60, 22) and w.seconds[0] == 60
    near = 0.5 * (1 - 16 / 50) ** 2 + 0.5 * (1 - 0.8 / 3) ** 2
    index = 100 * (0.35 * (72 / 150) ** 2 + 0.40 * near + 0.10 * 0.2)
    expected = {"speed": (72 / 150) ** 2, "acceleration": 0, "closeness": near, "lane offset": 0.2,
                "speed above the traffic": 0.2,
                "following time below 1 s": 1, "a90": 0, "memory of 5 min": index / 100, "time 15% over the limit": 1,
                "time below 0.5 s": 0, "hard brakes": 0, "all time below 1 s": 1, "memory of 10 s": index / 100,
                "mean danger": 0.04, "headway": 0.8, "inverse headway": 1.25, "gap": 16, "change of headway": 0,
                "predicted short headway": 1, "headway to nearest vehicle": 0.8, "relative speed of nearest vehicle": 0}
    for name, value in expected.items():
        assert x[name] == pytest.approx(value, abs=1e-5), name


def test_inputs_do_not_change_when_more_seconds_follow():
    d = drive().assign(speed_kmh=np.linspace(50, 100, 60), gap_m=np.linspace(40, 10, 60))
    short, long = watch(d[d["t"] < 30], longest=60), watch(d, longest=60)
    assert np.allclose(short.inputs[0, :29], long.inputs[0, :29])


def test_relative_inputs_use_the_reference_vehicles_only():
    x = np.arange(101, dtype=np.float32).reshape(-1, 1, 1)
    reference = np.arange(101) <= 80
    z = relative(x, np.ones(101, int), np.zeros(101), reference)
    assert z[40, 0, 0] == 0 and z[60, 0, 0] == pytest.approx(20 / 40)


def test_fit_separates_two_groups():
    random = np.random.default_rng(0)
    y = random.random(400) < 0.2
    x = random.normal(size=(400, 22)) + 2 * y[:, None]
    w = fit.fit([(x, y), (x, y)], COMPLETE)
    assert fit.balanced_accuracy(fit.log_odds(w, x, COMPLETE) > 0, y) > 95


def test_rule_and_halves():
    d = drive()
    assert data.breaks_rule(d).all()                                    # 0.8 s and 20% above the limit
    assert not data.breaks_rule(d.assign(gap_m=30.0, speed_kmh=60.0)).any()
    assert len(data.judged_half(d)) == 30


def test_answers_of_the_simple_rules():
    odds = np.tile(np.linspace(0, 3, 30), (2, 1)) * np.array([[1], [-1]])
    r = agent.Recordings(odds, np.zeros((2, 30, 19)), np.zeros((2, 30)), np.array([True, False]), np.array([30, 30]), np.ones(2))
    label, seconds = agent.simple_limit(r, 1.0)
    assert list(label) == [True, False] and list(seconds) == [11, 11]
    assert list(agent.simple_limit(r, 0.0)[1]) == [agent.FIRST] * 2     # never before 5 s
    assert list(agent.fixed_time(r, 60)[1]) == [30, 30]                 # the car leaves after 30 s


def test_vehicle_ahead_from_positions():
    rows = [(v, t, x + 10.0 * t, 0.0, 0.0, "car") for v, x in (("a", 0.0), ("b", 20.0)) for t in range(5)]
    p = pd.DataFrame(rows, columns=["vid", "t", "x", "y", "heading", "kind"])
    watched = p[["vid", "t"]].assign(k=p["t"], speed_kmh=36.0)
    out = inputs_from_positions(p, watched, roundabout=True).set_index(["vid", "k"])
    assert out.loc[("a", 4), "headway"] == pytest.approx((20 - 4.6) / 10)
    assert out.loc[("a", 4), "relative_speed"] == pytest.approx(0) and out.loc[("a", 4), "short_share"] == 0
    assert out.loc[("b", 4), "headway"] == 8                            # nobody ahead


def test_transfer_inputs():
    c = transfer.cars_of(drive(vid="s/normal_r0.1")).iloc[0]
    assert c["r"] == pytest.approx(0.2) and c["h"] == 1 and c["a90"] == 0


def test_optimised_index_terms():
    trip = {k: drive()[k].to_numpy(float) for k in ("t", "speed_kmh", "accel", "gap_m", "wave_m", "speed_limit_kmh")}
    windows = pd.DataFrame({"trip": ["a"], "end": [59.0]})
    x = ai_opt.inputs(windows, {"a": trip})[0]
    near = 0.5 * (1 - 16 / 50) ** 2 + 0.5 * (1 - 0.8 / 3) ** 2
    index = 100 * (0.35 * 0.48 ** 2 + 0.40 * near + 0.10 * 0.2)
    assert x == pytest.approx([0.48 ** 2, 0, near, 0.2, index, 1, 0, 0, 0])
    assert ai_opt.plain_index(x[None])[0] == pytest.approx(index)
