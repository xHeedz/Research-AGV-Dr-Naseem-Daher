"""Measures and the logistic regression shared by the scripts."""
import numpy as np
import pandas as pd


def auc(score, positive):
    """chance that a random positive scores above a random negative; ties count one half"""
    score, positive = np.asarray(score, float), np.asarray(positive, bool)
    known = ~np.isnan(score)
    score, positive = score[known], positive[known]
    p, n = positive.sum(), (~positive).sum()
    if not p or not n:
        return float("nan")
    rank = pd.Series(score).rank().to_numpy()
    return float((rank[positive].sum() - p * (p + 1) / 2) / (p * n))


def auc_of_columns(scores, positive):
    return np.array([auc(scores[:, j], positive) for j in range(scores.shape[1])])


def weighted_scores(terms, weights):
    """(windows, terms) with NaN and (sets, terms) weights -> (windows, sets) scores from 0 to 100, unknown terms left out"""
    known = ~np.isnan(terms)
    total, weight = np.where(known, terms, 0.0) @ weights.T, known.astype(float) @ weights.T
    with np.errstate(invalid="ignore", divide="ignore"):
        return 100.0 * total / np.where(weight > 0, weight, np.nan)


def balanced_accuracy(label, positive):
    label, positive = np.asarray(label, bool), np.asarray(positive, bool)
    return float(0.5 * (label[positive].mean() + (~label[~positive]).mean()))


def cut_off_equal_errors(score, positive):
    """the training score at which both kinds of error are equally frequent"""
    c = np.sort(score)[::5]
    return c[int(np.argmin([abs((score[positive] > x).mean() - (score[~positive] <= x).mean()) for x in c]))]


def cut_off_best_accuracy(score, positive, values=99):
    """the training quantile with the highest balanced accuracy"""
    c = np.unique(np.quantile(score, np.linspace(0.01, 0.99, values)))
    return float(c[int(np.argmax([balanced_accuracy(score > x, positive) for x in c]))])


def standardised_logistic(X, y, l2=1e-2, steps=25):
    """logistic regression on standardised inputs with an L2 penalty; returns the function that scores new rows"""
    mean, spread = X.mean(0), X.std(0) + 1e-9
    A, b = np.c_[np.ones(len(X)), (X - mean) / spread], np.zeros(X.shape[1] + 1)
    for _ in range(steps):
        p = 1 / (1 + np.exp(-np.clip(A @ b, -30, 30)))
        b += np.linalg.solve(A.T @ (A * (p * (1 - p))[:, None]) + l2 * len(A) * np.eye(len(b)),
                             A.T @ (y - p) - l2 * len(A) * b)
    return lambda Z: np.c_[np.ones(len(Z)), (Z - mean) / spread] @ b


def resampled_trips(trip, positive, repeats=2000):
    """rows of `repeats` resamples of whole trips, aggressive and normal trips drawn separately"""
    where, random = {t: np.flatnonzero(trip == t) for t in np.unique(trip)}, np.random.default_rng(0)
    names = [np.unique(trip[positive]), np.unique(trip[~positive])]
    return [np.concatenate([where[t] for group in names for t in random.choice(group, len(group))]) for _ in range(repeats)]
