"""
Fitting and scoring of the complete model: a logistic regression on inputs relative to the local traffic.

The simulated cars of the seven US settings are fitted together with labelled local cars. Local cars carry five times
the total weight, and inside each source both classes carry the same weight. A car is labelled aggressive when the
log odds are above 0, which is a probability above 0.5.
"""
import numpy as np

L2 = 1e-2
SOURCE_WEIGHT = (0.2, 1.0)                   # simulated US cars, local cars
LENGTHS = (3, 5, 8, 12, 17, 25, 35, 50, 70, 100, 120)       # watched seconds for which weights are fitted


def logistic_fit(X, y, row_weight, l2=L2, steps=50):
    """intercept and weights of a logistic regression with an L2 penalty, by Newton steps"""
    X, w = np.c_[np.ones(len(X)), X], np.zeros(X.shape[1] + 1)
    for _ in range(steps):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        gradient = X.T @ (row_weight * (p - y)) / len(y) + l2 * np.r_[0, w[1:]]
        hessian = (X * (row_weight * p * (1 - p))[:, None]).T @ X / len(y) + l2 * np.eye(len(w))
        w -= np.linalg.solve(hessian, gradient)
    return w


def fit(sources, columns, source_weight=SOURCE_WEIGHT):
    """sources: list of (inputs, aggressive) with one row per car; returns intercept and weights"""
    X = np.concatenate([x[:, columns] for x, _ in sources])
    y = np.concatenate([a for _, a in sources]).astype(int)
    w = np.concatenate([np.where(a, 0.5 / max(a.mean(), 1e-9), 0.5 / max(1 - a.mean(), 1e-9)) / len(a) * s
                        for (_, a), s in zip(sources, source_weight)])
    balance = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
    share = w / balance
    return logistic_fit(X, y, balance * share / share.mean())


def log_odds(w, x, columns):
    return w[0] + x[..., columns] @ w[1:]


def last_second(cars):
    """inputs of every car at the last second it was watched"""
    return cars["inputs"][np.arange(len(cars["seconds"])), cars["seconds"] - 1]


def fit_complete(simulated, local, columns):
    """weights of the model that answers after everything has been seen"""
    return fit([(last_second(simulated), simulated["aggressive"]), (last_second(local), local["aggressive"])], columns)


def fit_every_length(simulated, local, columns, keep_leavers=True):
    """
    One set of weights per watched length n.

    keep_leavers: a car that left before second n counts with its last second. Without it only cars still in view are
    used, a source with too few of them is left out, and when no source is left the previous weights are kept. The
    final model keeps them; the agents were trained on the version without.
    """
    out, previous = {}, None
    for n in LENGTHS:
        rows, weight = [], []
        for c, w in zip((simulated, local), SOURCE_WEIGHT):
            x, y, seconds = c["inputs"], c["aggressive"], c["seconds"]
            if keep_leavers:
                rows.append((x[np.arange(len(seconds)), np.minimum(seconds, n) - 1], y))
                weight.append(w)
                continue
            seen = seconds >= n
            if x.shape[1] >= n and seen.sum() >= 40 and 5 <= y[seen].sum() < seen.sum():
                rows.append((x[seen, n - 1], y[seen]))
                weight.append(w)
        out[n] = previous = fit(rows, columns, weight if len(rows) > 1 else [1.0]) if rows else previous
    return out


def log_odds_over_time(weights, inputs, columns):
    """(cars, seconds) log odds after every second, with the weights of the nearest shorter fitted length"""
    out = np.zeros(inputs.shape[:2])
    for n in range(1, inputs.shape[1] + 1):
        w = weights[max([k for k in LENGTHS if k <= n] or [LENGTHS[0]])]
        out[:, n - 1] = log_odds(w, inputs[:, n - 1], columns)
    return out


def balanced_accuracy(label, aggressive):
    """in percent"""
    label, aggressive = np.asarray(label, bool), np.asarray(aggressive, bool)
    return 50 * (label[aggressive].mean() + (~label[~aggressive]).mean())
