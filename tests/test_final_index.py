"""The index of the paper against values worked out by hand."""
import numpy as np
import pytest

from model.final_index import closeness, index_score


def score(speed_kmh, acceleration, gap_m, offset_m, alpha=0.5):
    near = closeness(gap_m, speed_kmh / 3.6, alpha)
    return index_score([(speed_kmh / 150) ** 2, acceleration / 5, near, offset_m / 1.5])


def test_example_of_the_paper():
    # 110 km/h, 0.8 m/s2, 20 m, 0.3 m: 18.8 + 2.4 + 19.4 + 2.0 points
    assert closeness(20.0, 110 / 3.6, 0.5) == pytest.approx(0.5 * 0.6 ** 2 + 0.5 * (1 - 20 / (110 / 3.6) / 3) ** 2)
    assert score(110, 0.8, 20.0, 0.3) == pytest.approx(42.65, abs=0.02)


def test_a_larger_gap_lowers_the_score():
    assert score(110, 0.8, 55.0, 0.3) == pytest.approx(26.4, abs=0.05)


def test_an_unknown_gap_is_left_out():
    known = 0.35 * (110 / 150) ** 2 + 0.15 * 0.16 + 0.10 * 0.2
    assert score(110, 0.8, np.nan, 0.3) == pytest.approx(100 * known / 0.60)


def test_closeness_ends_at_50_m_and_3_s():
    assert closeness(60.0, 10.0, 0.5) == 0
    assert closeness(40.0, 10.0, 0.0) == 0                              # 4 s
    assert closeness(40.0, 10.0, 1.0) == pytest.approx(0.04)            # 40 of 50 m
