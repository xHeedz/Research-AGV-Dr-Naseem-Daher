"""
The index of Section III of the paper:

    AI = 100 (0.35 v^2 + 0.15 a + 0.40 g^2 + 0.10 l)

v = speed / 150 km/h, a = |acceleration| / 5 m/s^2, l = |lane offset| / 1.5 m, each at most 1. g^2 is the squared closeness
to the vehicle ahead, a mix of metres and seconds with the share alpha of the metres. A term whose signal is unknown (NaN)
is left out and the other weights are rescaled.
"""
import numpy as np

WEIGHTS = np.array([0.35, 0.15, 0.40, 0.10])     # speed, acceleration, gap, lane
ALPHA = {"highway": 0.5, "urban": 0.5, "weather": 0.2}


def closeness(gap_m, speed_ms, alpha):
    """squared closeness; 0 beyond 50 m and 3 s"""
    gap_m, speed_ms = np.asarray(gap_m, float), np.asarray(speed_ms, float)
    headway = gap_m / np.maximum(speed_ms, 0.5)
    metres = np.where(gap_m <= 50, (1 - gap_m / 50) ** 2, 0.0)
    seconds = np.where(headway <= 3, (1 - headway / 3) ** 2, 0.0)
    return np.where(np.isnan(gap_m), np.nan, alpha * metres + (1 - alpha) * seconds)


def index_score(terms):
    """terms: (..., 4) array of v^2, a, g^2 and l; returns 0 to 100"""
    terms = np.asarray(terms, float)
    known = ~np.isnan(terms)
    total = (np.where(known, terms, 0.0) * WEIGHTS).sum(axis=-1)
    return 100 * total / np.maximum((known * WEIGHTS).sum(axis=-1), 1e-9)
