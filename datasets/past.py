"""
Rules shared by all loaders so that a value at one second never uses a later one.

The speed of a second is the value measured at that second, without smoothing. The acceleration is the change since the
row before. Readings with their own clock (camera, map, DriveSafe) are the latest ones at or before the second.
"""
import numpy as np

ACCEL_LIMIT = 9.0                            # m/s2, larger changes are cut


def acceleration(speed_ms, t):
    """change of speed since the previous row, unknown in the first row"""
    out = np.full(len(t), np.nan)
    if len(t) > 1:
        out[1:] = np.clip(np.diff(speed_ms) / np.diff(t), -ACCEL_LIMIT, ACCEL_LIMIT)
    return out


def latest(times, t, oldest):
    """position in the sorted `times` of the latest entry at or before every t, and whether it is at most `oldest` s old"""
    i = np.searchsorted(times, t, side="right") - 1
    known = i >= 0
    i = np.maximum(i, 0)
    return i, known & (t - np.asarray(times)[i] <= oldest)
