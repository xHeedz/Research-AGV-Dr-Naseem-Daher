"""the vector must agree with the index and leave unknown signals out"""
import numpy as np

from model.driver_state import describe, load_model
from model.final_index import index_score


def test_points_sum_to_the_index():
    v, a, g, y = np.full(30, 110.0), np.full(30, 0.8), np.full(30, 20.0), np.full(30, 0.3)
    s = describe(v, a, g, y, np.full(30, 120.0))
    thw = 20 / (110 / 3.6)
    terms = [(110 / 150) ** 2, 0.16, 0.5 * (1 - 20 / 50) ** 2 + 0.5 * (1 - thw / 3) ** 2, 0.2]
    assert abs(s.score - index_score(terms)) < 1e-9 and abs(sum(s.points.values()) - s.score) < 1e-9
    assert round(s.score, 1) == 42.6                      # the worked example of the report
    assert s.behaviours == {"tailgating": 1.0, "speeding": 0.0, "harsh": 0.0, "weaving": 0.0}


def test_unknown_gap_is_left_out():
    n = np.full(30, np.nan)
    s = describe(np.full(30, 90.0), np.zeros(30), n, np.zeros(30), n)
    assert np.isnan(s.behaviours["tailgating"]) and np.isnan(s.behaviours["speeding"]) and s.known["gap"] == 0
    assert abs(s.score - 100 * 0.35 * 0.36 / 0.6) < 1e-9
    assert np.isfinite(s.vector()).all()


def test_empty_road_is_known_and_calm():
    s = describe(np.full(30, 90.0), np.zeros(30), np.zeros(30), np.zeros(30), np.full(30, 100.0))
    assert s.known["gap"] == 1 and s.points["gap"] == 0 and s.behaviours["tailgating"] == 0


def test_probability_rises_with_aggressive_driving():
    m, one = load_model(), np.ones(60)
    calm = describe(100 * one, 0.1 * one, 60 * one, 0.1 * one, 120 * one, "highway", m)
    rude = describe(138 * one, 0.5 * one, 15 * one, 0.3 * one, 120 * one, "highway", m)
    assert 0 < calm.probability < 0.3 and 0.9 < rude.probability < 1
