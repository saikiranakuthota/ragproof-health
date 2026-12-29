"""Ranking and classification metrics."""
import math

import numpy as np


def recall_at_k(ranked: list, relevant: set, k: int) -> float:
    return len(set(ranked[:k]) & relevant) / len(relevant)


def precision_at_k(ranked: list, relevant: set, k: int) -> float:
    return len(set(ranked[:k]) & relevant) / k


def mrr_at_k(ranked: list, relevant: set, k: int) -> float:
    for rank, doc in enumerate(ranked[:k], start=1):
        if doc in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked: list, relevant: set, k: int) -> float:
    dcg = sum(1 / math.log2(r + 1) for r, d in enumerate(ranked[:k], start=1) if d in relevant)
    ideal = sum(1 / math.log2(r + 1) for r in range(1, min(len(relevant), k) + 1))
    return dcg / ideal


def bootstrap_diff(a: list, b: list, n: int = 10000, seed: int = 0) -> tuple:
    """Mean of (b - a) with a paired bootstrap 95% interval."""
    diff = np.asarray(b) - np.asarray(a)
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), (n, len(diff)))].mean(axis=1)
    return float(diff.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def precision_recall_f1(truth, pred) -> tuple:
    truth, pred = np.asarray(truth, bool), np.asarray(pred, bool)
    tp = int((truth & pred).sum())
    p = tp / max(int(pred.sum()), 1)
    r = tp / max(int(truth.sum()), 1)
    return p, r, 2 * p * r / max(p + r, 1e-12)


def auroc(truth, scores) -> float:
    """Probability that a random positive outscores a random negative (ties count half)."""
    truth, scores = np.asarray(truth, bool), np.asarray(scores, float)
    pos, neg = scores[truth], np.sort(scores[~truth])
    wins = np.searchsorted(neg, pos, "left") + np.searchsorted(neg, pos, "right")
    return float(wins.sum() / (2 * len(pos) * len(neg)))


def best_f1_threshold(truth, scores) -> float:
    grid = np.linspace(0.01, 0.99, 99)
    return float(max(grid, key=lambda t: precision_recall_f1(truth, np.asarray(scores) >= t)[2]))
