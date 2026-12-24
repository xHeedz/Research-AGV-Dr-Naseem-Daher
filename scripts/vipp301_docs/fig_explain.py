"""figure for the final report: the final formula on one UAH driver (D2, motorway), score second by second split into
its four terms (60 s average), aggressive trip as stacked areas and the normal trip of the same driver as a dashed line"""
import os
import sys

import numpy as np
import pandas as pd

import figures as f
from figures import plt, RED, INK

f.OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tex", "fig")
sys.path.insert(0, f.REPO)
from datasets.windows import per_second_terms  # noqa: E402

W = np.array([0.35, 0.15, 0.40, 0.10])          # final formula, equation (7)


def contrib(u, trip):
    p = u[u["vid"] == trip].sort_values("t")
    T = np.c_[(p["speed_kmh"] / 150).clip(upper=1) ** 2, (p["accel"].abs() / 5).clip(upper=1), p["t_prox2"], p["t_wave"]]
    T = pd.DataFrame(np.nan_to_num(T) * W * 100).rolling(60, min_periods=10).mean().to_numpy()
    return (p["t"] - p["t"].iloc[0]).to_numpy() / 60, T


def main():
    u = per_second_terms(pd.read_csv(os.path.join(f.REPO, "data", "clean", "uah.csv.gz")))
    pick = [t for t in sorted(u["vid"].unique()) if "D2" in t and "MOTORWAY" in t]
    aggr = next(t for t in pick if "AGGRESSIVE" in t)
    norm = next(t for t in pick if "NORMAL" in t)
    fig, ax = plt.subplots(figsize=(7.4, 2.75))
    t, T = contrib(u, aggr)
    ax.stackplot(t, T.T, colors=[RED, "#D9A0AE", "#5A5A5A", "#BDBDBD"], alpha=0.92,
                 labels=["speed", "acceleration", "gap", "lane"])
    t2, T2 = contrib(u, norm)
    ax.plot(t2, T2.sum(1), color=INK, lw=1.6, ls=(0, (4, 2.5)), label="normal trip, total")
    ax.set_xlabel("Minutes into the trip")
    ax.set_ylabel("Index, 60 s average")
    ax.set_ylim(0, 58)
    ax.set_xlim(0, 16)
    ax.legend(frameon=False, fontsize=10, ncol=5, loc="upper left", handlelength=1.4, columnspacing=1.1)
    print("aggressive", aggr, "mean", np.nanmean(T.sum(1)).round(1), "| normal", norm, "mean",
          np.nanmean(T2.sum(1)).round(1), "| gap share of the difference",
          round((np.nanmean(T[:, 2]) - np.nanmean(T2[:, 2])) / (np.nanmean(T.sum(1)) - np.nanmean(T2.sum(1))), 2),
          "| speed share", round((np.nanmean(T[:, 0]) - np.nanmean(T2[:, 0])) / (np.nanmean(T.sum(1)) - np.nanmean(T2.sum(1))), 2))
    f.save(fig, "explain_report")


if __name__ == "__main__":
    main()
