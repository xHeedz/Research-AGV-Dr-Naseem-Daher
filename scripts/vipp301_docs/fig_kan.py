"""learned curves of six inputs, redrawn in the style of the report from data/kan_curves.csv"""
import os
from figures import csv, plt, RED, GREY
K = csv("kan_curves")
NAMES = [("speed", "speed"), ("accel", "acceleration"), ("gap (m)", "closeness (m)"), ("lane", "lane offset"), ("headway", "closeness (s)"), ("TTC", "time to collision")]
fig, axes = plt.subplots(2, 3, figsize=(6.6, 4.1))
for ax, (key, title) in zip(axes.ravel(), NAMES):
    for data, col, lab in (("uah", RED, "real (UAH)"), ("planted", GREY, "simulated")):
        c = K[(K["data"] == data) & (K["input"] == key) & (K["in_data_range"])].sort_values("x")
        ax.plot(c["x"], c["phi"] - c["phi"].iloc[0], color=col, lw=2.2, label=lab)
    ax.axhline(0, color="#dddddd", lw=0.8, zorder=0)
    ax.set_title(title, fontsize=14)
    ax.tick_params(labelsize=11)
    ax.locator_params(nbins=4)
axes[0, 0].legend(frameon=False, fontsize=12, loc="upper left", handlelength=1.2)
for ax in axes[1]:
    ax.set_xlabel("scaled signal", fontsize=12.5)
for ax in axes[:, 0]:
    ax.set_ylabel("contribution", fontsize=12.5)
fig.tight_layout(w_pad=0.6, h_pad=0.7)
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tex", "fig", "kan_report.png"), dpi=200, bbox_inches="tight", facecolor="white")
