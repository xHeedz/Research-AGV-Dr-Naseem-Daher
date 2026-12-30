"""
Signals derived from the cleaned tables: time to collision, speed relative to the limit and to the traffic, difference from
the acceleration of a calm driver, and the danger of every second.

The calm driver follows the Intelligent Driver Model (Treiber, Hennecke and Helbing 2000) with the parameters below and
wants to drive at the limit, or at the speed of the traffic where no limit is known.
"""
import numpy as np

IDM = dict(a=1.5, b=2.0, T=1.5, s0=2.0, delta=4.0)            # m/s2, m/s2, s, m
TTC_MAX_S = 4.0


def idm_accel(v, gap, dv, v0):
    """acceleration of the calm driver; v, closing speed dv and desired speed v0 in m/s, gap in m (0 or NaN: free road)"""
    free = IDM["a"] * (1.0 - (v / np.maximum(v0, 1.0)) ** IDM["delta"])
    with np.errstate(invalid="ignore", divide="ignore"):
        s_star = IDM["s0"] + np.maximum(0.0, v * IDM["T"] + v * dv / (2.0 * np.sqrt(IDM["a"] * IDM["b"])))
        inter = IDM["a"] * (s_star / gap) ** 2
    follow = np.isfinite(gap) & (gap > 0) & np.isfinite(dv)
    return np.clip(np.where(follow, free - inter, free), -9.0, IDM["a"])


def add_signals(d):
    """adds closing_ms, ttc_s, rel_limit, rel_traffic and idm_res; NaN where unknown"""
    d = d.sort_values(["vid", "t"]).copy()
    v = d["speed_kmh"].to_numpy(float) / 3.6
    gap = d["gap_m"].to_numpy(float)
    vid = d["vid"].to_numpy()
    t = d["t"].to_numpy(float)
    closing = np.full(len(d), np.nan)
    for back in (1, 2):                      # over the last two seconds where possible, otherwise over the last one
        now, before = slice(back, None), slice(None, -back)
        ok = (vid[now] == vid[before]) & np.isclose(t[now] - t[before], back, atol=0.3) & (gap[now] > 0) & (gap[before] > 0)
        change = np.where(ok, (gap[before] - gap[now]) / back, np.nan)
        change = np.where(np.abs(change) > 10.0, np.nan, change)         # the vehicle ahead has changed
        closing[now] = np.where(np.isnan(change), closing[now], change)
    lead = d["leader"].to_numpy(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        ttc = np.where(closing > 0.1, gap / closing, np.inf)
    ttc = np.where(lead == 0, np.inf, ttc)
    ttc = np.where((lead == 1) & np.isnan(closing), np.nan, ttc)
    ttc = np.where(np.isnan(lead), np.nan, ttc)
    lim = d["speed_limit_kmh"].to_numpy(float) if "speed_limit_kmh" in d else np.full(len(d), np.nan)
    trf = d["traffic_kmh"].to_numpy(float) if "traffic_kmh" in d else np.full(len(d), np.nan)
    sp = d["speed_kmh"].to_numpy(float)
    rel_limit = (sp - lim) / lim
    rel_traffic = (sp - trf) / np.maximum(trf, 10.0)
    v0 = np.where(np.isfinite(lim), lim, np.where(np.isfinite(trf), trf, 130.0)) / 3.6
    a_idm = idm_accel(v, np.where(lead == 1, gap, np.nan), np.nan_to_num(closing, nan=0.0), v0)
    a_idm = np.where((lead == 1) & np.isnan(closing), np.nan, a_idm)
    a_idm = np.where(np.isnan(lead), np.nan, a_idm)
    res = d["accel"].to_numpy(float) - a_idm
    d["closing_ms"], d["ttc_s"], d["rel_limit"], d["rel_traffic"], d["idm_res"] = closing, ttc, rel_limit, rel_traffic, res
    return d


def danger_per_second(d):
    """0 to 1: the larger of (1 - TTC / 4 s)^2 and (1 - headway / 1 s)^2; unknown counts as 0"""
    v, gap, ttc = d["speed_kmh"].to_numpy(float) / 3.6, d["gap_m"].to_numpy(float), d["ttc_s"].to_numpy(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        headway = np.where(gap > 0, gap / np.maximum(v, 0.5), np.inf)
        collision = np.where(ttc < TTC_MAX_S, (1 - ttc / TTC_MAX_S) ** 2, 0.0)
    return np.maximum(collision, np.where(headway < 1, (1 - headway) ** 2, 0.0))
