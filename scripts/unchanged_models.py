"""
Section VI.A: three models fitted on the six UAH drivers and applied without change to other traffic.

    python scripts/unchanged_models.py

AI_opt, the plain index and the four cues alone. The cut off is the one with the best balanced accuracy on UAH. Tests:
simulated highway, city and autobahn (seeds 7 to 9, planted type, windows of 60 s every 30 s) and highD (rule broken in the
second half of the track, judged on the first half). Also counts how often each group follows closely and brakes hard,
in simulation over all twenty seeds.

Writes results/unchanged_models.csv and results/unchanged_models_cues.csv.
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from complete_model.data import breaks_rule  # noqa: E402
from model.ai_opt import count  # noqa: E402
from model.final_index import ALPHA, closeness, index_score  # noqa: E402
from model.statistics import auc, balanced_accuracy, cut_off_best_accuracy, standardised_logistic  # noqa: E402
from paths import clean_table, result  # noqa: E402

TERMS, CUES = ["speed", "acceleration", "closeness", "lane offset"], ["over", "close", "brakes", "accelerations"]
MODELS = {"AI_opt": TERMS + ["memory"] + CUES, "plain index": None, "four cues alone": CUES}
MEMORY, G = 300.0, 9.81                      # s, m/s2
COLUMNS = ["vid", "group", "label", "environment", "scenario", "t", "speed_kmh", "accel", "gap_m", "wave_m", "speed_limit_kmh"]


def table(d, windows):
    """one row per window; windows: function that turns the seconds of a car into a list of (start, end)"""
    d = d[d["speed_kmh"] >= 5].sort_values(["vid", "t"])
    t, v, a, gap, limit = (d[c].to_numpy(float) for c in ("t", "speed_kmh", "accel", "gap_m", "speed_limit_kmh"))
    near = np.where(np.isnan(gap), np.nan, closeness(np.where(gap > 0, gap, 1e9), v / 3.6, d["environment"].map(ALPHA)))
    terms = np.c_[np.minimum(v / 150, 1) ** 2, np.minimum(np.abs(a) / 5, 1), near, np.minimum(np.abs(d["wave_m"]) / 1.5, 1)]
    over = np.where(limit > 0, v > 1.15 * limit, np.nan)
    close = np.where(gap > 0, gap / np.maximum(v / 3.6, 0.5), np.inf) < 0.5
    vid, label = d["vid"].to_numpy(), d["label"].to_numpy()
    starts = np.flatnonzero(np.r_[True, vid[1:] != vid[:-1]])
    rows = []
    for i, j in zip(starts, np.r_[starts[1:], len(vid)]):
        known = ~np.isnan(terms[i:j])
        x = np.where(known, terms[i:j], 0)
        for start, end in windows(t[i:j]):
            now, past = (t[i:j] > start) & (t[i:j] <= end), t[i:j] <= end
            fade = np.exp(-(end - t[i:j][past]) / MEMORY)[:, None]
            weight = (known[past] * fade).sum(0)
            memory = np.where(weight > 0, (x[past] * fade).sum(0) / np.maximum(weight, 1e-9), np.nan)
            mean = np.where(known[now].any(0), x[now].sum(0) / np.maximum(known[now].sum(0), 1), np.nan)
            o, minute = over[i:j][now], 60 / max(now.sum(), 1)
            rows.append([label[i], *mean, index_score(mean), index_score(memory), np.nanmean(o) if np.isfinite(o).any() else 0.0,
                         close[i:j][now].mean(), count(a[i:j][now] < -0.19 * G, a[i:j][now]) * minute,
                         count(a[i:j][now] > 0.12 * G, a[i:j][now]) * minute])
    out = pd.DataFrame(rows, columns=["label", *TERMS, "index", "memory", *CUES])
    return out.assign(aggressive=out["label"] == "aggressive")


def every_minute(t):
    return [(end - 60, end) for end in np.arange(t[0] + 60, t[-1] + 1e-9, 30)]


def first_half(t):
    return [(t[0] - 1, t[len(t) // 2 - 1])] if len(t) >= 10 else []


def highd(number=20000):
    d = pd.read_csv(clean_table("highd"), usecols=COLUMNS)
    d = d[d["vid"].isin(pd.Series(d["vid"].unique()).sample(number, random_state=0))].sort_values(["vid", "t"])
    k, n = d.groupby("vid").cumcount(), d.groupby("vid")["t"].transform("size")
    second = k >= n // 2
    broken = breaks_rule(d)[second].groupby(d["vid"][second]).mean() >= 0.5
    return d.assign(label=d["vid"].map(broken).map({True: "aggressive", False: "normal"}))


def cue_rates(groups):
    """share of moving seconds below 0.5 s headway, and seconds of hard braking per minute"""
    rows = []
    for name, d in groups.items():
        d = d[d["speed_kmh"] >= 5]
        d = d.assign(close=(d["gap_m"] > 0) & (d["gap_m"] / (d["speed_kmh"] / 3.6) < 0.5), brakes=60.0 * (d["accel"] < -0.19 * G).where(d["accel"].notna()))
        for label, g in d.groupby("label"):
            rows.append({"traffic": name, "drivers": label, "time_below_half_a_second": g["close"].mean(),
                         "seconds_of_hard_braking_per_minute": g["brakes"].mean()})
    return pd.DataFrame(rows)


def main():
    real = pd.read_csv(clean_table("uah"))
    real = real[real["label"].isin(["aggressive", "normal"])]
    us, german, fresh = (pd.read_csv(clean_table(n), usecols=COLUMNS) for n in ("planted", "planted_de", "planted_fresh"))
    every = pd.concat([us, german, fresh])
    rates = cue_rates({"UAH": real, "simulated highways": every[every["scenario"].isin(["highway_low", "highway_medium",
                                                                                       "autobahn_medium"])],
                       "simulated jam": every[every["scenario"] == "jam_jam"]})
    rates.to_csv(result("unchanged_models_cues.csv"), index=False, float_format="%.4f")
    print(rates.round(4).to_string(index=False), "\n")

    us, german = (d[d["label"].isin(["aggressive", "normal"])] for d in (us, german))
    tests = {}                               # test windows, and windows of seeds 0 to 6 that place a local cut off
    for name, d in (("simulated highway", us[us["environment"] == "highway"]),
                    ("simulated city", us[us["environment"] == "urban"]),
                    ("simulated autobahn", german)):
        tests[name] = [table(d[d["group"] >= 7], every_minute), table(d[d["group"] <= 6], every_minute)]
    tests["highD, rule broken later"] = [table(highd(), first_half), None]
    train, rows = table(real, every_minute), []
    y = train["aggressive"].to_numpy()
    for model, columns in MODELS.items():
        if columns:
            x = np.nan_to_num(train[columns].to_numpy(float))
            fitted = standardised_logistic(x, y.astype(float))
            score = lambda w: fitted(np.nan_to_num(w[columns].to_numpy(float)))  # noqa: E731
        else:
            score = lambda w: w["index"].to_numpy()  # noqa: E731
        cut = cut_off_best_accuracy(score(train), y)
        for name, (w, local) in tests.items():
            s, a = score(w), w["aggressive"].to_numpy()
            own = np.nan if local is None else cut_off_best_accuracy(score(local), local["aggressive"].to_numpy())
            rows.append({"model": model, "test": name, "windows": len(w), "aggressive_share": a.mean(), "auc": auc(s, a),
                         "balanced_accuracy": balanced_accuracy(s > cut, a),
                         "balanced_accuracy_local_cut_off": np.nan if local is None else balanced_accuracy(s > own, a)})
    rows = pd.DataFrame(rows)
    rows.to_csv(result("unchanged_models.csv"), index=False, float_format="%.4f")
    print(rows.round(3).to_string(index=False))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main()
