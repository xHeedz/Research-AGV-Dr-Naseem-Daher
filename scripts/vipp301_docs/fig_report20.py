"""figures of the final report with the words used in its text (city, motorway, observer)"""
import os
import numpy as np
import figures as f
from figures import csv, plt, RED, GREY, LIGHT
f.OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tex", "fig")

a, b = csv("sumo_npc_aggressiveness_before_fix")["ai_score"], csv("sumo_npc_aggressiveness")["ai_score"]
print("medians", a.median(), b.median())
fig, ax = plt.subplots(figsize=(5.6, 3.3))
bins = np.arange(0, 102, 2)
ax.hist(a, bins, density=True, color=GREY, label=f"before (median {a.median():.1f})")
ax.hist(b, bins, density=True, color=RED, label=f"after (median {b.median():.1f})")
ax.set_xlabel("aggressiveness index")
ax.set_ylabel("density")
ax.legend(frameon=False)
f.save(fig, "city_before_after_report")

o = csv("other_vehicles_summary")
R = ["highway", "autobahn", "urban"]
v = {k: [float(o[(o.scenario == r) & (o["view"] == k)]["AUC_aggr_vs_normal"].iloc[0]) for r in R] for k in ("ego_view", "god_view")}
f.grouped(["highway", "motorway", "city"], {"one observer": v["ego_view"], "three or more": [0.92, 0.85, 0.96], "exact data": v["god_view"]},
          [GREY, RED, LIGHT], "others_report", (0.5, 1.02), "AUC, aggressive against normal", size=(6.2, 3.5))
g = csv("ai_opt_generalize")
t = list(g["test"].unique())
f.grouped(["highway\n(simulated)", "city\n(simulated)", "motorway\n(simulated)", "highD\n(Germany)"],
          {n: [float(g[(g.model == k) & (g.test == x)]["AUC"].iloc[0]) for x in t] for n, k in
           (("formula", "formula only"), (r"AI$_{\rm opt}$", "AI_opt"), ("cues alone", "DriveSafe cues only"))},
          [RED, GREY, LIGHT], "transfer_report", (0.3, 1.05), "AUC, fitted on UAH only", size=(6.6, 3.5))

r = csv("planted_runs")
r = r[r["scenario"].isin(["highway", "jam"])]
D3 = ["low", "medium", "jam"]
fig, ax = plt.subplots(figsize=(5.6, 3.3))
for c, col, ls in (("aggressive", RED, "-"), ("normal", "#222222", "-"), ("conservative", GREY, "-")):
    q = r.groupby("density")[f"median_score_{c}"]
    m, sd = q.mean().reindex(D3), q.std().reindex(D3)
    print(c, m.round(2).tolist(), "rise", round(m["jam"] - m["low"], 2), "seeds", q.count().reindex(D3).tolist())
    ax.errorbar(range(3), m, yerr=2.262 * sd / np.sqrt(10), marker="o", color=col, ls=ls, lw=2, capsize=3)
    ax.text(2.08, m["jam"], c, va="center", color=col)
ax.set_xticks(range(3))
ax.set_xticklabels(["light traffic", "medium", "jam"])
ax.set_xlim(-0.15, 2.75)
ax.set_ylabel("median score")
f.save(fig, "density_report")
