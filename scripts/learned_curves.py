"""
Section III.B: one learned curve per input, which suggested the shapes of the speed and acceleration terms.

    python scripts/learned_curves.py

An additive Kolmogorov Arnold network (model/kan.py) is trained on windows of 10 s to tell aggressive from normal drivers:
simulated drivers (seeds 0 to 6, planted type) and UAH drivers (instruction). Unknown inputs are left out.

Writes results/learned_curves_auc.csv     AUC on simulated seeds 7 to 9 and on every UAH driver held out
       results/learned_curves_shapes.csv  simple shape that fits each curve best
       results/figures/learned_curves.pdf
"""
import os
import sys

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from datasets.signals import add_signals  # noqa: E402
from model.kan import AdditiveKAN, symbolic_fit  # noqa: E402
from model.statistics import auc  # noqa: E402
from paths import FIG_DIR, clean_table, result  # noqa: E402

INPUTS = ["speed", "acceleration", "gap", "headway", "lane offset", "time to collision", "speed against the limit",
          "speed against the traffic", "difference from a calm driver"]
COLUMNS = ["vid", "group", "label", "t", "speed_kmh", "accel", "gap_m", "wave_m", "leader", "speed_limit_kmh", "traffic_kmh"]


def windows(name):
    """means of the inputs over 10 s, every 5 s, with at least 8 known seconds; an input known for less than half is unknown"""
    d = pd.read_csv(clean_table(name), usecols=COLUMNS)
    d = add_signals(d[d["label"].isin(["aggressive", "normal"]) & (d["speed_kmh"] >= 5)])
    gap = d["gap_m"]
    headway = np.where(gap > 0, gap / np.maximum(d["speed_kmh"] / 3.6, 0.5), np.inf)
    unknown = gap.isna()
    x = pd.DataFrame({
        "speed": d["speed_kmh"] / 150, "acceleration": (d["accel"].abs() / 5).clip(upper=1),
        "gap": (1 - gap / 50).clip(0, 1), "headway": np.where(unknown, np.nan, np.clip(1 - headway / 3, 0, 1)),
        "lane offset": (d["wave_m"].abs() / 1.5).clip(upper=1), "time to collision": (1 - d["ttc_s"] / 4).clip(0, 1),
        "speed against the limit": d["rel_limit"].clip(-0.5, 0.5), "speed against the traffic": d["rel_traffic"].clip(-0.5, 0.5),
        "difference from a calm driver": (d["idm_res"] / 3).clip(-1, 1)})
    block = ((d["t"] - d.groupby("vid")["t"].transform("min")) // 5).astype(int)
    g = x.assign(seconds=1.0).groupby([d["vid"], block.rename("block")])
    total, count = g.sum(), g.count()
    later = lambda b: b.rename(index=lambda k: k - 1, level="block")  # noqa: E731
    total, count = total.add(later(total), fill_value=0), count.add(later(count), fill_value=0)
    mean = (total / count.where(count >= total["seconds"].to_numpy()[:, None] / 2))[INPUTS]
    mean = mean[total["seconds"] >= 8].reset_index("block", drop=True)
    return mean.join(d.groupby("vid")[["group", "label"]].first())


def train(x, aggressive, epochs=400, smoothness=1e-3):
    torch.manual_seed(0)
    network = AdditiveKAN(x.shape[1], grid_size=5, degree=3)
    x, y = torch.tensor(x, dtype=torch.float32), torch.tensor(aggressive, dtype=torch.float32)
    weight = torch.where(y > 0.5, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
    optimiser = torch.optim.Adam(network.parameters(), lr=0.02)
    for _ in range(epochs):
        optimiser.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(network(x), y, reduction="none")
        ((loss * weight).mean() + smoothness * (network.coef ** 2).sum()).backward()
        optimiser.step()
    return network


def unpack(w):
    return w[INPUTS].to_numpy(float), (w["label"] == "aggressive").to_numpy()


def judge(network, w):
    x, y = unpack(w)
    with torch.no_grad():
        return auc(network(torch.tensor(x, dtype=torch.float32)).numpy(), y)


def main():
    simulated, real, random = windows("planted"), windows("uah"), np.random.default_rng(0)
    fit = simulated[simulated["group"] <= 6]
    fit = pd.concat([g.iloc[random.permutation(len(g))[:20000]] for _, g in fit.groupby("label")])
    networks = {"simulated": (train(*unpack(fit)), fit), "UAH": (train(*unpack(real)), real)}
    rows = [{"test": "simulated, seeds 7 to 9", "auc": judge(networks["simulated"][0], simulated[simulated["group"] >= 7])}]
    for d in np.unique(real["group"]):
        rows.append({"test": f"UAH {d}, held out",
                     "auc": judge(train(*unpack(real[real["group"] != d])), real[real["group"] == d])})
    areas = pd.DataFrame(rows)
    areas.to_csv(result("learned_curves_auc.csv"), index=False, float_format="%.4f")
    print(areas.round(3).to_string(index=False), "\n")

    fig, axes = plt.subplots(3, 3, figsize=(7.2, 5.6))
    shapes = []
    for i, (ax, name) in enumerate(zip(axes.flat, INPUTS)):
        for (source, (network, w)), colour in zip(networks.items(), ("#1F66B0", "#D55E00")):
            if w[name].notna().sum() < 100:
                continue
            x, y = network.curve_points(i)
            low, high = np.nanpercentile(w[name], [1, 99])
            seen = (x >= low) & (x <= high)
            if seen.sum() <= 5:
                continue
            shape, factor, _, fit_quality = symbolic_fit(x[seen], y[seen])
            shapes.append({"trained_on": source, "input": name, "shape": shape, "factor": factor, "r2": fit_quality})
            ax.plot(x[seen], y[seen] - y[seen][0], color=colour, label=source)
        ax.set_title(name, fontsize=9)
        ax.tick_params(labelsize=7)
    axes.flat[0].legend(fontsize=8, frameon=False)
    fig.supylabel("added to the log odds", fontsize=9)
    fig.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, "learned_curves.pdf"))
    shapes = pd.DataFrame(shapes)
    shapes.to_csv(result("learned_curves_shapes.csv"), index=False, float_format="%.4f")
    print(shapes.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
