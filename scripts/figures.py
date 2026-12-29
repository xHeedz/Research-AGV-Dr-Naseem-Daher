"""
Figures 1 and 2 of the paper. They need no recordings.

    python scripts/figures.py

Writes results/figures/overview.pdf (Fig. 1) and results/figures/terms.pdf (Fig. 2).
"""
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from model.final_index import ALPHA, WEIGHTS, closeness  # noqa: E402
from paths import FIG_DIR  # noqa: E402

BLUE, ORANGE, GREEN, GOLD, INK = "#1F66B0", "#D55E00", "#007A5A", "#D9A400", "#222222"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "text.color": INK, "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#888888", "axes.linewidth": 0.7,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False})


def save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def overview():
    fig, ax = plt.subplots(figsize=(7.16, 1.34))

    def box(x, y, w, h, title, text, color=None):
        filled, color = color is not None, color or BLUE
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012", lw=1.0, ec=color,
                                    fc=color if filled else "white", mutation_aspect=4.8))
        ink, two = "white" if filled else INK, "\n" in title
        ax.text(x + w / 2, y + h - (0.12 if two else 0.085), title, ha="center", va="center", weight="bold", color=ink,
                fontsize=8.2, linespacing=1.05)
        ax.text(x + w / 2, y + (h - (0.22 if two else 0.13)) / 2, text, ha="center", va="center", color=ink, fontsize=7.8,
                linespacing=1.25)

    def arrow(start, end):
        ax.annotate("", end, start, arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8, shrinkA=0, shrinkB=0, mutation_scale=8))

    box(0.00, 0.17, 0.155, 0.66, "Signals", "speed $v$, gap $s$,\nmagnitude of\nacceleration $|a|$,\nlane offset $y$")
    box(0.185, 0.17, 0.155, 0.66, "Normalised\nfeatures",
        "$\\hat v^2,\\ \\hat a,\\ \\hat g^2,\\ \\hat\\ell$\nfrom 0 to 1,\nunknown left out")
    box(0.37, 0.17, 0.205, 0.66, "Driver aggressiveness\nindex", "weighted sum,\n0 to 100, read\nterm by term", BLUE)
    box(0.635, 0.545, 0.165, 0.455, "$\\mathbf{AI}_{\\mathbf{opt}}$", "memory, fixed\nlimits: one place", BLUE)
    box(0.635, 0.0, 0.165, 0.455, "Complete model", "all cues, relative\nto local traffic", GREEN)
    box(0.84, 0.0, 0.16, 0.455, "PPO agent", "label now or\nkeep watching")
    arrow((0.155, 0.5), (0.185, 0.5))
    arrow((0.34, 0.5), (0.37, 0.5))
    for y in (0.7725, 0.2275):
        ax.plot([0.575, 0.605, 0.605], [0.5, 0.5, y], color=INK, lw=0.8)
        arrow((0.605, y), (0.635, y))
    arrow((0.7175, 0.545), (0.7175, 0.455))
    arrow((0.80, 0.2275), (0.84, 0.2275))
    ax.set_xlim(-0.005, 1.005)
    ax.set_ylim(-0.01, 1.01)
    ax.axis("off")
    save(fig, "overview")


def terms():
    """points that every term adds to the index, highway and city"""
    plt.rcParams.update({"font.size": 7.8, "legend.fontsize": 7, "lines.linewidth": 1.4})
    fig, ax = plt.subplots(1, 4, figsize=(5.7, 0.76), sharey=True, gridspec_kw={"wspace": 0.12})
    points = 100 * WEIGHTS
    v, a, s, y = np.linspace(0, 180, 300), np.linspace(-7, 7, 300), np.linspace(0, 110, 400), np.linspace(-2, 2, 300)
    ax[0].plot(v, points[0] * np.minimum(v / 150, 1) ** 2, color=BLUE)
    ax[0].set(xlabel="speed $v$ (km/h)", xticks=[0, 50, 100, 150], ylabel="points", ylim=(0, 42), yticks=[0, 20, 40])
    ax[1].plot(a, points[1] * np.minimum(np.abs(a) / 5, 1), color=ORANGE)
    ax[1].text(-3.6, 17.5, "braking", ha="center", fontsize=7)
    ax[1].text(3.6, 17.5, "speeding up", ha="center", fontsize=7)
    ax[1].set_xlabel("acceleration $a$ (m/s$^2$)")
    for speed, colour, style in ((130, "#00513B", "-"), (80, "#00916B", "--"), (30, "#4DB899", ":")):
        ax[2].plot(s, points[2] * closeness(s, speed / 3.6, ALPHA["highway"]), color=colour, ls=style, label=f"{speed} km/h")
    ax[2].legend(handlelength=1.8, loc="upper right", borderpad=0)
    ax[2].set_xlabel("gap $s$ (m)")
    ax[3].plot(y, points[3] * np.minimum(np.abs(y) / 1.5, 1), color=GOLD)
    ax[3].set_xlabel("lane offset $y$ (m)")
    save(fig, "terms")


if __name__ == "__main__":
    overview()
    terms()
