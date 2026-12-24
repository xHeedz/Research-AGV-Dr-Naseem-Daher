"""diagram of the transfer procedure for the section on generalisation of the final report"""
import os
import figures as f
from figures import plt, RED, GREY, INK
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

f.OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tex", "fig")

STEPS = [
    ("1  Train", "UAH\nsix labelled drivers"),
    ("2  Test on new people", "one driver held out\nat a time"),
    ("3  Apply unchanged", "USA, Germany,\nsimulated roads"),
    ("4  Find the cause", "of every failure,\non single cases"),
    ("5  Change one thing", "then retrain or refit\nand test again"),
]

fig, ax = plt.subplots(figsize=(10.4, 2.35))
ax.set_xlim(0, 10.4)
ax.set_ylim(-0.75, 1.55)
ax.axis("off")
w, h, gap = 1.78, 1.12, 0.36
xs = [0.1 + i * (w + gap) for i in range(len(STEPS))]
for i, (x, (head, body)) in enumerate(zip(xs, STEPS)):
    edge = RED if i in (2, 4) else GREY
    ax.add_patch(FancyBboxPatch((x, 0.1), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc="white", ec=edge, lw=1.6))
    ax.text(x + w / 2, 0.1 + h - 0.24, head, ha="center", va="center", fontsize=11.5, weight="bold", color=INK)
    ax.text(x + w / 2, 0.1 + 0.36, body, ha="center", va="center", fontsize=10, color=INK, linespacing=1.15)
    if i < len(STEPS) - 1:
        ax.add_patch(FancyArrowPatch((x + w + 0.03, 0.1 + h / 2), (x + w + gap - 0.03, 0.1 + h / 2),
                                     arrowstyle="-|>", mutation_scale=12, color=INK, lw=1.2))
# loop from step 5 back to step 3: the next road or country
x3, x5 = xs[2] + w / 2, xs[4] + w / 2
ax.add_patch(FancyArrowPatch((x5, 0.08), (x3, 0.08), connectionstyle="arc3,rad=-0.32",
                             arrowstyle="-|>", mutation_scale=12, color=RED, lw=1.3))
ax.text((x3 + x5) / 2, -0.62, "next road or country", ha="center", va="center", fontsize=10, color=RED, style="italic")
f.save(fig, "generalisation_chain")
print("saved", os.path.join(f.OUT, "generalisation_chain.png"))
