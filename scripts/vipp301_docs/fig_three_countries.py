"""figure of the US to Germany to India transfer for the final report and the final presentation:
balanced accuracy per road on the final test seeds (15 to 19), US model applied unchanged (L0) against the adapted model
(L3), from data/transfer_three_countries.csv (scripts/transfer_three_countries.py)"""
import os

import numpy as np

import figures as f
from figures import plt, RED, LIGHT, INK, GREY

f.OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tex", "fig")
ORDER = [("Highway, light traffic", "US"), ("Highway, medium traffic", "US"), ("Jam", "US"), ("Merge", "US"),
         ("Intersection", "US"), ("Roundabout", "US"), ("Bad weather", "US"), ("Autobahn", "Germany"),
         ("Indian arterial", "India"), ("Indian junction", "India")]
SHORT = {"Indian arterial": "Arterial", "Indian junction": "Junction"}


def main(split="final test", name="three_countries", size=(7.4, 4.3), vfont=9.5):
    r = f.csv("transfer_three_countries")
    r = r[(r["T"] == 120) & (r["model"] == "index + cues") & (r["split"] == split)]
    v = r.pivot_table(index="environment", columns="level", values="balanced_acc")
    labels = [f"{SHORT.get(e, e)} ({c})" if c != "US" else e for e, c in ORDER]
    l0 = 100 * v.loc[[e for e, _ in ORDER], "L0"].to_numpy()
    l3 = 100 * v.loc[[e for e, _ in ORDER], "L3"].to_numpy()
    fig, ax = plt.subplots(figsize=size)
    y = np.arange(len(ORDER))[::-1]
    ax.barh(y + 0.19, l0, 0.36, color=LIGHT, label="US model, unchanged")
    ax.barh(y - 0.19, l3, 0.36, color=RED, label="after local adaptation")
    for yy, a, b in zip(y, l0, l3):
        ax.text(a + 0.4, yy + 0.19, f"{a:.1f}", va="center", fontsize=vfont, color=GREY)
        ax.text(b + 0.4, yy - 0.19, f"{b:.1f}", va="center", fontsize=vfont, color=INK)
    ax.axvline(90, color=INK, lw=1, ls=(0, (4, 3)))
    ax.text(90.2, y[0] + 0.62, "90%", fontsize=10, color=INK)
    for k in (6.5, 7.5):          # separators between the US, German and Indian roads (below y[0])
        ax.axhline(y[0] - k, color="#DDDDDD", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(50, 102)
    ax.set_xlabel("Balanced accuracy on unseen simulation seeds (%)")
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.45, 1.0), fontsize=10.5)
    f.save(fig, name)


if __name__ == "__main__":
    main()                                                        # presentation
    main(name="three_countries_report", size=(7.4, 3.7), vfont=8.5)   # report, shorter
