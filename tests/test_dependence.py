"""Plan I34: the statistic, its permutation null and its controls."""
import numpy as np
import pandas as pd
import pytest

from t20skill import dependence as D


def innings(n_inn=1500, balls=15, phi=0.0, seed=0):
    rng = np.random.default_rng(seed)
    e = np.zeros((n_inn, balls)); e[:, 0] = rng.normal(size=n_inn)
    for t in range(1, balls):
        e[:, t] = phi * e[:, t - 1] + np.sqrt(1 - phi ** 2) * rng.normal(size=n_inn)
    return np.repeat(np.arange(n_inn), balls), e.ravel()


def test_pairs_and_rho_by_hand():
    g, e = np.array([0, 0, 0, 1, 1]), np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    x, y, gg = D.pairs(g, e)
    assert list(x) == [2.0, 3.0, 5.0] and list(y) == [1.0, 2.0, 4.0] and list(gg) == [0, 0, 1]
    assert D.rho(x, y) == pytest.approx((2 * 1 + 3 * 2 + 5 * 4) / np.sqrt((4 + 9 + 25) * (1 + 4 + 16)))


def test_a_planted_dependence_is_recovered_and_flagged_and_independence_is_not():
    g, e = innings(phi=0.05)
    x, y, gg = D.pairs(g, e)
    r, lo, hi = D.rho_interval(x, y, gg)
    assert lo < 0.05 < hi and lo > 0 and D.permutation_p(g, e, draws=199)[0] < 0.05
    g0, e0 = innings(phi=0.0, seed=2)
    x, y, gg = D.pairs(g0, e0)
    r0, lo0, hi0 = D.rho_interval(x, y, gg)
    assert lo0 < 0 < hi0 and D.permutation_p(g0, e0, draws=199)[0] > 0.05


def test_the_interval_covers_the_truth_about_as_often_as_claimed():
    cover = 0
    for s in range(40):
        g, e = innings(n_inn=500, phi=0.0, seed=100 + s)
        x, y, gg = D.pairs(g, e)
        r, lo, hi = D.rho_interval(x, y, gg); cover += lo < 0 < hi
    assert cover >= 34                                       # 95% nominal, 40 trials


def test_the_permutation_null_keeps_the_short_sequence_bias():
    """Within-innings shuffles of independent short sequences give a null centred at zero: the test is not oversized."""
    g, e = innings(n_inn=300, balls=6, phi=0.0, seed=7)
    ps = [D.permutation_p(g, np.random.default_rng(s).normal(size=len(e)), draws=99, seed=s)[0] for s in range(40)]
    assert sum(p < 0.05 for p in ps) <= 7


def test_shuffling_all_balls_destroys_planted_dependence_and_a_common_innings_level_is_not_order_dependence():
    g, e = innings(phi=0.3, seed=4)
    x, y, _ = D.pairs(g, np.random.default_rng(0).permutation(e))
    assert abs(D.rho(x, y)) < 0.03
    level = np.repeat(np.random.default_rng(5).normal(size=1500), 15) + np.random.default_rng(6).normal(size=1500 * 15)   # an innings level, no order effect
    x, y, _ = D.pairs(g, level)
    assert D.rho(x, y) > 0.2                                  # raw rho is high because innings differ
    p, excess = D.permutation_p(g, level, draws=199)
    assert p > 0.05 and abs(excess) < 0.03                    # the permutation null absorbs it: no order dependence
