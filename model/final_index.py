"""
The final aggressiveness index (30 Nov 2026) and the memory of watched seconds.

    AI = 100 (0.35 v^2 + 0.15 a + 0.40 g^2 + 0.10 l)

v = speed / 150 km/h, a = |acceleration| / 5 m/s^2, l = |lane offset| / 1.5 m, each limited to 1;
g^2 = squared closeness to the car ahead, metres and time headway mixed by alpha (0.5 highway and city, 0.2 weather).
A term whose signal is missing (NaN) is left out and the other weights are rescaled.
Chosen among 72 combinations of shapes by scripts/shape_combos.py.
"""
import numpy as np

WEIGHTS = np.array([0.35, 0.15, 0.40, 0.10])     # speed, acceleration, gap, lane
ALPHA = {"highway": 0.5, "urban": 0.5, "weather": 0.2}


def closeness(gap_m, speed_ms, alpha):
    """squared closeness, metres and seconds mixed; 0 when no car is within range"""
    gap_m, speed_ms = np.asarray(gap_m, float), np.asarray(speed_ms, float)
    headway = gap_m / np.maximum(speed_ms, 0.5)
    metres = np.where(gap_m <= 50, (1 - gap_m / 50) ** 2, 0.0)
    seconds = np.where(headway <= 3, (1 - headway / 3) ** 2, 0.0)
    return np.where(np.isnan(gap_m), np.nan, alpha * metres + (1 - alpha) * seconds)


def index_score(terms):
    """terms: (..., 4) array of v^2, a, g^2, l; NaN where the signal is missing; returns 0..100"""
    terms = np.asarray(terms, float)
    known = ~np.isnan(terms)
    total = (np.where(known, terms, 0.0) * WEIGHTS).sum(axis=-1)
    return 100 * total / np.maximum((known * WEIGHTS).sum(axis=-1), 1e-9)


def aggressiveness_index(v, a, g2, lane):
    """inputs scaled to 0..1, NaN where the signal is missing; returns 0..100"""
    return index_score(np.stack(np.broadcast_arrays(np.asarray(v, float) ** 2, a, g2, lane), axis=-1))


def watched_memory(terms, tau=300.0):
    """terms: one row per watched second, oldest first; recent seconds count more"""
    terms = np.asarray(terms, float)
    age = np.arange(len(terms))[::-1]            # 0 for the most recent second
    weight = np.exp(-age / tau)[:, None]
    known = ~np.isnan(terms)
    mean = (np.where(known, terms, 0) * weight).sum(0) / np.maximum((known * weight).sum(0), 1e-9)
    return index_score(np.where(known.any(0), mean, np.nan))
