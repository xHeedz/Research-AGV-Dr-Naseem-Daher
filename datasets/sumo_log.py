"""
Simulation log at 10 Hz (scripts/simulate_drivers.py), reduced to one row per vehicle and second in the way of the real
recordings (datasets/past.py).
"""
import numpy as np
import pandas as pd

from datasets.past import acceleration


def per_second(raw):
    """raw: rows of one vehicle"""
    r = raw.sort_values("t")
    whole = np.isclose(r["t"].to_numpy() % 1.0, 0.0, atol=1e-6) | np.isclose(r["t"].to_numpy() % 1.0, 1.0, atol=1e-6)
    s = r[whole]
    t = np.round(s["t"].to_numpy(float))
    v = s["speed_ms"].to_numpy(float)
    return pd.DataFrame({"t": t, "speed_kmh": v * 3.6, "accel": acceleration(v, t),
                         "gap_m": s["gap_m"].to_numpy(float), "wave_m": np.abs(s["lat_m"].to_numpy(float)),
                         "lane": s["lane"].to_numpy(), "edge": s["edge"].to_numpy()})
