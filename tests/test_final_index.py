"""hand values for the final index (worked example of the final report) and the watched memory"""
import numpy as np
import pytest

from model.final_index import aggressiveness_index, closeness, index_score, watched_memory


def test_worked_example():
    g2 = closeness(20.0, 110 / 3.6, 0.5)
    assert g2 == pytest.approx(0.4857, abs=1e-3)                       # 0.5 x 0.36 + 0.5 x (1 - 0.6545 / 3)^2
    assert aggressiveness_index(110 / 150, 0.8 / 5, g2, 0.3 / 1.5) == pytest.approx(42.65, abs=0.02)


def test_falling_back_lowers_the_score():
    g2 = closeness(55.0, 110 / 3.6, 0.5)
    assert aggressiveness_index(110 / 150, 0.8 / 5, g2, 0.3 / 1.5) == pytest.approx(26.4, abs=0.05)


def test_missing_gap_is_left_out():
    g2 = closeness(np.nan, 110 / 3.6, 0.5)
    expected = 100 * (0.35 * (110 / 150) ** 2 + 0.15 * 0.16 + 0.10 * 0.2) / 0.60
    assert aggressiveness_index(110 / 150, 0.8 / 5, g2, 0.3 / 1.5) == pytest.approx(expected)


def test_watched_memory_weights_recent_seconds():
    terms = np.array([[0, 0, 0, 0], [1, 1, 1, 1]], float)
    w = np.exp(-1 / 300)
    assert watched_memory(terms) == pytest.approx(100 / (1 + w))
    assert watched_memory(terms[1:]) == pytest.approx(index_score(terms[1]))
