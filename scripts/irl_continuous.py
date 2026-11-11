"""
Inverse RL with a band per driver, on the continuous planted drivers (scripts/continuous_drivers.py), where each car's
true parameters are known.

    python scripts/irl_continuous.py [--prior 2.0] [--workers 6] [--prior-mode iso|eb]

Per car: reward weights theta (model/irl.py: progress, progress^2, headway, headway^2, discomfort), maximum a
posteriori with a prior N(theta0, S) around the population fit theta0 of the training cars (seeds 0 to 6):
  iso  S = I / (2 prior)                     (default)
  eb   S = how much theta varies between training drivers (empirical Bayes: covariance of an iso first pass minus the
       mean estimation noise)
mu = least squares map of theta to z, fitted on the training cars.
Two bands per car:
  Laplace       w' Cov w, Cov = inverse Hessian of the MAP objective: how sharply the car's own decisions pin theta
                down (reported as a diagnostic: with about 100 decisions it hardly depends on the car)
  calibrated    spread of the training residuals z - mu among cars with a similar number of informative decisions
                (decisions taken while following within 4 s; quartile bins): the band used for coverage
Checks on test seeds 7 to 9: desired headway (from theta) against the true tau; desired speed against the true speed
factor; Spearman of mu with z; 90% band coverage; band width per bin of informative decisions.
Outputs data/irl_continuous_cars.csv, data/irl_continuous_summary.csv
"""
import argparse
import os
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA_DIR  # noqa: E402
from model.irl import decisions, desired_headway_s, desired_speed_kmh, fit  # noqa: E402

TEST_SEEDS = (7, 8, 9)
Z90 = 1.645
MIN_DEC = 30


def objective(f, y, theta0, P):
    """sum of choice NLL + 0.5 (theta - theta0)' P (theta - theta0): P is the prior precision (P = prior x 2 I for the
    isotropic first pass)"""
    X, yy, th0, PP = (torch.tensor(f, dtype=torch.float64), torch.tensor(y, dtype=torch.long),
                      torch.tensor(theta0, dtype=torch.float64), torch.tensor(P, dtype=torch.float64))
    return lambda th: (torch.nn.functional.cross_entropy(X @ th, yy, reduction="sum")
                       + 0.5 * (th - th0) @ PP @ (th - th0))


def fit_car(args):
    f, y, theta0, P = args
    torch.set_num_threads(1)
    obj = objective(f, y, theta0, P)
    th = torch.tensor(theta0, dtype=torch.float64).clone().requires_grad_(True)
    opt = torch.optim.LBFGS([th], max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = obj(th)
        loss.backward()
        return loss
    opt.step(closure)
    t = th.detach()
    H = torch.autograd.functional.hessian(obj, t).numpy()
    return t.numpy(), np.linalg.inv(H + 1e-9 * np.eye(len(t)))


def informative(f):
    """decisions taken while following within 4 s (headway feature of the keep speed choice below its cap)"""
    from model.irl import A_GRID
    return int((f[:, int(np.flatnonzero(A_GRID == 0.0)[0]), 2] < 1.0).sum())


def main(prior, workers, prior_mode):
    d = pd.read_csv(os.path.join(DATA_DIR, "clean", "continuous.csv.gz"))
    d = d[d["speed_kmh"] >= 5.0]
    d["gap_m"] = d["gap_m"].fillna(0.0)
    cars = []
    for vid, g in d.groupby("vid", sort=False):
        f, y = decisions(g.sort_values("t"))
        if len(y) >= MIN_DEC:
            r = g.iloc[0]
            cars.append({"vid": vid, "f": f, "y": y, "seed": int(r["group"]), "environment": r["environment"],
                         "z": float(r["z"]), "tau": float(r["true_tau"]), "speedFactor": float(r["true_speedFactor"]),
                         "informative": informative(f)})
    train = [c for c in cars if c["seed"] not in TEST_SEEDS]
    print(f"{len(cars)} cars with at least {MIN_DEC} decisions, {len(train)} for training", flush=True)
    theta0 = fit(np.concatenate([c["f"] for c in train]), np.concatenate([c["y"] for c in train]), iters=200)
    iso = 2 * prior * np.eye(len(theta0))
    with Pool(workers) as pool:
        P = iso
        if prior_mode == "eb":
            first = pool.map(fit_car, [(c["f"], c["y"], theta0, iso) for c in train], chunksize=20)
            spread = np.cov(np.array([t for t, _ in first]).T) - np.mean([cv for _, cv in first], axis=0)
            evals, evecs = np.linalg.eigh(spread)
            P = np.linalg.inv(evecs @ np.diag(np.maximum(evals, 1e-4)) @ evecs.T)
        out = pool.map(fit_car, [(c["f"], c["y"], theta0, P) for c in cars], chunksize=20)
    for c, (th, cov) in zip(cars, out):
        c["theta"], c["cov"] = th, cov
    T = np.array([c["theta"] for c in train])
    zt = np.array([c["z"] for c in train])
    b = np.linalg.lstsq(np.c_[np.ones(len(T)), T], zt, rcond=None)[0]
    w = b[1:]
    rows = []
    for c in cars:
        rows.append({"vid": c["vid"], "seed": c["seed"], "environment": c["environment"], "decisions": len(c["y"]),
                     "informative": c["informative"], "z": c["z"], "tau": c["tau"], "speedFactor": c["speedFactor"],
                     "mu": float(np.clip(b[0] + w @ c["theta"], 0, 1)), "sigma_laplace": float(np.sqrt(w @ c["cov"] @ w)),
                     "desired_headway_s": float(desired_headway_s(c["theta"])),
                     "desired_speed_kmh": float(desired_speed_kmh(c["theta"])),
                     **{f"theta_{i}": float(v) for i, v in enumerate(c["theta"])}})
    r = pd.DataFrame(rows)
    tr = r[~r["seed"].isin(TEST_SEEDS)]
    edges = np.unique(np.quantile(tr["informative"], [0, 0.25, 0.5, 0.75, 1.0]))
    edges[0], edges[-1] = -np.inf, np.inf
    r["info_bin"] = pd.cut(r["informative"], edges, labels=False)
    sd = (tr["z"] - tr["mu"]).groupby(r.loc[tr.index, "info_bin"]).std()
    r["sigma"] = r["info_bin"].map(sd)
    r.to_csv(os.path.join(DATA_DIR, "irl_continuous_cars.csv"), index=False)
    te = r[r["seed"].isin(TEST_SEEDS)]
    hw = te.dropna(subset=["desired_headway_s"])
    sp = te.dropna(subset=["desired_speed_kmh"])
    summ = {"prior_mode": prior_mode, "test_cars": len(te), "median_decisions": float(te["decisions"].median()),
            "median_informative": float(te["informative"].median()),
            "spearman_mu_z": float(te["mu"].rank().corr(te["z"].rank())), "mae": float((te["mu"] - te["z"]).abs().mean()),
            "mean_sigma": float(te["sigma"].mean()),
            "coverage90": float(((te["z"] - te["mu"]).abs() <= Z90 * te["sigma"]).mean()),
            "laplace_sigma_median": float(te["sigma_laplace"].median()),
            "laplace_coverage90": float(((te["z"] - te["mu"]).abs() <= Z90 * te["sigma_laplace"]).mean()),
            "headway_cars": len(hw), "spearman_headway_tau": float(hw["desired_headway_s"].rank().corr(hw["tau"].rank())),
            "speed_cars": len(sp), "spearman_speed_factor": float(sp["desired_speed_kmh"].rank().corr(sp["speedFactor"].rank()))}
    for k, (bn, g) in enumerate(te.groupby("info_bin")):
        summ[f"bin{k + 1}_informative"] = f"{int(g['informative'].min())}-{int(g['informative'].max())}"
        summ[f"bin{k + 1}_sigma"] = float(g["sigma"].mean())
        summ[f"bin{k + 1}_laplace"] = float(g["sigma_laplace"].median())
        summ[f"bin{k + 1}_spearman"] = float(g["mu"].rank().corr(g["z"].rank()))
    pd.DataFrame([summ]).to_csv(os.path.join(DATA_DIR, "irl_continuous_summary.csv"), index=False)
    for k, v in summ.items():
        print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    p = argparse.ArgumentParser()
    p.add_argument("--prior", type=float, default=2.0)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--prior-mode", default="iso", choices=["iso", "eb"])
    a = p.parse_args()
    main(a.prior, a.workers, a.prior_mode)
