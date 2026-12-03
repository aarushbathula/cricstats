"""Shrinkage, within-group demeaning and the player bootstrap. Shared by every analysis."""

import numpy as np
import pandas as pd

from .config import SEED


def shrink(total, n, s2):
    """Empirical-Bayes per-ball rates from totals: shrink each mean toward the weighted grand mean by its own noise."""
    m = total / n
    mu = np.average(m, weights=n)
    tau2 = max(np.average((m - mu) ** 2 - s2 / n, weights=n), 1e-9)
    return mu + tau2 / (tau2 + s2 / n) * (m - mu)


def demean(D, cols, by=("side", "season")):
    """Remove group means, so league-wide drift in scoring cannot count as forecasting skill."""
    D = D.copy()
    cols = list(dict.fromkeys(cols))
    D[cols] = D[cols] - D.groupby(list(by))[cols].transform("mean")
    return D


def bootstrap(g, stat, draws=1000, seed=SEED, player="pid"):
    """Resample players (not rows: a player's seasons are dependent). stat(frame) -> dict. Returns draws as a frame."""
    g = g.reset_index(drop=True)
    rows = [v.index.values for _, v in g.groupby(player)]
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        [stat(g.iloc[np.concatenate([rows[i] for i in rng.integers(len(rows), size=len(rows))])]) for _ in range(draws)]
    )


def interval(draws, level=0.95):
    a = (1 - level) / 2
    return draws.quantile(a), draws.quantile(1 - a)


def bootstrap_two_way(g, stat, draws=2000, seed=SEED, player="pid", season="season"):
    """Resample players AND seasons together. Each draw gives every player and every season a bootstrap multiplicity; a row is
    repeated (player multiplicity x season multiplicity) times. Player-only intervals ignore that seasons differ."""
    g = g.reset_index(drop=True)
    pi, si = pd.factorize(g[player])[0], pd.factorize(g[season])[0]
    npl, nse = pi.max() + 1, si.max() + 1
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(draws):
        w = (
            np.bincount(rng.integers(npl, size=npl), minlength=npl)[pi]
            * np.bincount(rng.integers(nse, size=nse), minlength=nse)[si]
        )
        if w.sum() == 0:
            continue
        rows.append(stat(g.iloc[np.repeat(np.arange(len(g)), w)]))
    return pd.DataFrame(rows)


def holm(p, alpha=0.05):
    """Holm step-down: returns (adjusted p-values, reject flags) in the order given."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj, adj <= alpha


def p_two_sided(draws, null=0.0):
    """Two-sided bootstrap p-value for 'the statistic differs from null' (percentile method)."""
    d = np.asarray(draws, float)
    return float(min(1.0, 2 * min((d <= null).mean(), (d >= null).mean()) + 1.0 / (len(d) + 1)))
