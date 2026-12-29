"""Time to collision, relative speed, the calm driver and the danger of a second against values worked out by hand."""
import numpy as np
import pandas as pd

from datasets.signals import add_signals, danger_per_second, idm_accel


def test_calm_driver():
    # 25 m/s, 30 m gap, closing at 2 m/s, limit 120 km/h
    free = 1.5 * (1 - (25 / (120 / 3.6)) ** 4)
    wanted_gap = 2 + 25 * 1.5 + 25 * 2 / (2 * np.sqrt(3.0))
    a = idm_accel(np.array([25.0]), np.array([30.0]), np.array([2.0]), np.array([120 / 3.6]))[0]
    assert np.isclose(a, free - 1.5 * (wanted_gap / 30) ** 2)
    assert np.isclose(a, -3.82, atol=0.01)


def second_by_second(gaps, speed=132.0):
    return pd.DataFrame({"vid": "a", "t": np.arange(len(gaps), dtype=float), "speed_kmh": speed, "accel": 0.0, "gap_m": gaps,
                         "leader": 1.0, "speed_limit_kmh": 120.0, "traffic_kmh": 110.0})


def test_time_to_collision_and_relative_speed():
    s = add_signals(second_by_second([30.0, 28.0, 26.0]))
    assert np.isclose(s["closing_ms"].iloc[1], 2.0) and np.isclose(s["ttc_s"].iloc[1], 14.0)
    assert np.isclose(s["rel_limit"].iloc[1], 0.1) and np.isclose(s["rel_traffic"].iloc[1], 0.2)
    assert np.isnan(s["ttc_s"].iloc[0])                                 # the closing speed needs the seconds on both sides


def test_danger():
    # 36 km/h, gap 8 m closing at 4 m/s: 2 s to collision gives 0.25, a headway of 0.8 s only 0.04
    s = add_signals(second_by_second([12.0, 8.0, 4.0], speed=36.0))
    d = danger_per_second(s)
    assert np.isclose(d[1], 0.25)
    assert np.isclose(d[2], 0.36)                                       # headway 0.4 s, closing speed unknown
