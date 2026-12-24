"""
Figure of the signal study: balanced accuracy on unseen UAH drivers when one candidate signal is added to the four
terms of the index (data/signal_study.csv from scripts/signal_study.py).

    python scripts/vipp301_docs/fig_signals.py
writes tex/fig/signals.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(HERE, "..", "..", "data"))
OUT = os.path.join(HERE, "tex", "fig", "signals.png")
MAROON, INK, PALE, RULE = "#7A1F2B", "#222222", "#C9B7BA", "#444444"
LABEL = {"o15": "time over the limit (> 15%)", "jerk90": "jerk (90th percentile)", "h05": "headway below 0.5 s",
         "rel_limit": "speed above the limit", "lc": "lane changes", "lat90": "cornering (lateral acc.)",
         "ttc": "time to collision", "h1": "following below 1 s", "negjerk": "large negative jerk",
         "a90": "90th percentile |a|", "v_std": "speed variability", "brake": "harsh brakes",
         "accel_ev": "harsh accelerations"}


def main():
    r = pd.read_csv(os.path.join(DATA, "signal_study.csv"))
    base = float(r[(r["kind"] == "base") & (r["variant"] == "four terms")]["balanced_accuracy"].iloc[0]) * 100
    a = r[r["kind"] == "add one to four terms"].copy()
    a["ba"] = a["balanced_accuracy"] * 100
    a = a.sort_values("ba")
    plt.rcParams.update({"font.family": "Arial", "font.size": 11, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK})
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    gain = a["ba"] - base
    colors = [MAROON if g >= 1.0 else PALE for g in gain]
    ax.barh(range(len(a)), a["ba"] - 76, left=76, color=colors, height=0.66)
    for i, (v, g) in enumerate(zip(a["ba"], gain)):
        ax.text(max(v, base) + 0.2, i, f"{v:.1f}" + (f"  (+{g:.1f})" if g >= 1.0 else ""), va="center", fontsize=10,
                color=INK, fontweight="bold" if g >= 1.0 else "normal")
    ax.axvline(base, color=RULE, lw=1.4, ls="--")
    ax.text(base - 0.15, len(a) - 0.35, f"four terms {base:.1f}", ha="right", va="center", fontsize=10, color=INK)
    ax.set_yticks(range(len(a)))
    ax.set_yticklabels([LABEL[c] for c in a["added"]])
    ax.set_xlim(76, 87.5)
    ax.set_xlabel("balanced accuracy on unseen UAH drivers (%), four terms + one signal")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT, dpi=220)
    print("written", OUT, "| base", round(base, 1))


if __name__ == "__main__":
    main()
