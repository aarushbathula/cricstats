"""Skill that drifts: a local-level Kalman filter per player.

    theta_t = theta_{t-1} + eta_t,  eta ~ N(0, q)        skill moves between seasons
    y_t     = theta_t + eps_t,      eps ~ N(0, s2/n_t)   mean residual over n_t deliveries
    theta at first appearance ~ N(0, tau^2)

tau and q are chosen at every cutoff by maximum likelihood of one-step-ahead errors, using only data up to the cutoff.
q = 0 is ordinary shrinkage in which old seasons never expire."""

import numpy as np
import pandas as pd

from . import features

TAU = [0.04, 0.06, 0.08, 0.10, 0.13, 0.17]
Q = [0.0, 1e-4, 3e-4, 1e-3, 2e-3, 4e-3, 8e-3]


def panel(d, key, sign):
    """players x seasons: weighted mean residual y and weighted count n."""
    g = d.assign(_v=d.xr * d.w).groupby([key, "season"])
    s, n = g._v.sum().unstack(fill_value=0.0), g.w.sum().unstack(fill_value=0.0)
    cols = sorted(n.columns)
    s, n = s.reindex(columns=cols, fill_value=0.0), n.reindex(columns=cols, fill_value=0.0)
    return (sign * (s / n.where(n > 0)).fillna(0.0)).values, n.values, n.index


def kalman(y, n, s2, tau2, q):
    """Filtered mean and variance after the last season, and the innovation log-likelihood, for all players at once."""
    m, P, ll = np.zeros(len(y)), np.full(len(y), np.nan), 0.0  # P = nan until a player first appears
    for t in range(y.shape[1]):
        obs, seen = n[:, t] > 0, ~np.isnan(P)
        P = np.where(seen, P + q, P)
        first = obs & ~seen
        P, m = np.where(first, tau2, P), np.where(first, 0.0, m)
        S = P[obs] + s2 / n[obs, t]
        v = y[obs, t] - m[obs]
        ll += -0.5 * np.sum(np.log(2 * np.pi * S) + v**2 / S)
        K = P[obs] / S
        m[obs] += K * v
        P[obs] *= 1 - K
    return m, P, ll


def forecast(d, side):
    """Next-season forecast (mean, sd) per player, and the fitted (tau, q). d: features.demeaned frame."""
    key, sign = ("batter_pid", 1.0) if side == "bat" else ("bowler_pid", -1.0)
    y, n, idx = panel(d, key, sign)
    s2 = float(np.average(d.xr**2, weights=d.w))
    best = None
    for tau in TAU:
        for q in Q:
            ll = kalman(y, n, s2, tau**2, q)[2]
            if best is None or ll > best[0]:
                best = (ll, tau, q)
    _, tau, q = best
    m, P, _ = kalman(y, n, s2, tau**2, q)
    return (
        pd.DataFrame({"ss_mean": m, "ss_sd": np.sqrt(np.nan_to_num(P, nan=tau**2) + q)}, index=idx),
        dict(tau=tau, q=q, s2=s2),
    )


def forecast_faced(d):
    """The batting forecast without wides, which a batter does not face. forecast() counts them; every published result and
    the frozen `drift` forecasts use it, so it is kept as it was and wides.py reports how little this changes."""
    return forecast(features.demeaned(d[d.faced == 1]), "bat")[0]
