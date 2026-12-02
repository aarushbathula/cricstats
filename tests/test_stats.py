"""Uncertainty and multiplicity helpers."""
import numpy as np
import pandas as pd
import pytest

from t20skill import stats


def test_player_bootstrap_resamples_whole_players():
    g = pd.DataFrame({"pid": np.repeat(np.arange(200), 30), "season": 0, "x": 1.0})
    share = stats.bootstrap(g, lambda f: dict(s=f.pid.nunique() / 200), draws=200)["s"].mean()
    assert 0.55 < share < 0.72                              # a row bootstrap would keep nearly every player (about 1.0)


def test_two_way_interval_is_wider_when_seasons_differ():
    rng = np.random.default_rng(0)
    n_p, n_s = 150, 10
    slope = rng.normal(0.4, 0.3, n_s)                       # the relationship changes from season to season
    g = pd.DataFrame([(p, s, x, slope[s] * x + rng.normal()) for p in range(n_p) for s in range(n_s) for x in [rng.normal()]],
                     columns=["pid", "season", "x", "y"])
    corr = lambda f: dict(r=f.x.corr(f.y))
    w = lambda d: np.subtract(*np.percentile(d.r, [97.5, 2.5]))
    assert w(stats.bootstrap_two_way(g, corr, draws=300)) > 1.5 * w(stats.bootstrap(g, corr, draws=300))


def test_two_way_is_reproducible_and_paired():
    g = pd.DataFrame({"pid": np.tile(np.arange(40), 5), "season": np.repeat(np.arange(5), 40), "a": np.random.default_rng(1).normal(size=200)})
    g["b"] = g.a + 1
    f = lambda t: dict(d=t.b.mean() - t.a.mean())
    d1, d2 = stats.bootstrap_two_way(g, f, draws=50), stats.bootstrap_two_way(g, f, draws=50)
    pd.testing.assert_frame_equal(d1, d2)
    assert np.allclose(d1.d, 1.0)                           # a paired difference has no sampling noise here


def test_holm_matches_a_hand_computation():
    adj, rej = stats.holm([0.01, 0.04, 0.03, 0.20])
    assert np.allclose(adj, [0.04, 0.09, 0.09, 0.20]) and list(rej) == [True, False, False, False]


def test_demean_removes_group_means_and_nothing_else():
    D = pd.DataFrame({"side": "bat", "season": [1, 1, 2, 2], "a": [1.0, 3.0, 10.0, 14.0]})
    out = stats.demean(D, ["a"])
    assert list(out.a) == [-1.0, 1.0, -2.0, 2.0]
    assert list(D.a) == [1.0, 3.0, 10.0, 14.0]               # the input is untouched


def test_shrink_is_toward_the_weighted_mean_and_bounded():
    n = pd.Series([5.0, 500.0, 500.0, 5.0]); total = pd.Series([1.0, 100.0, 300.0, 9.0])
    out = stats.shrink(total, n, 1.0)
    raw = total / n
    mu = np.average(raw, weights=n)
    assert ((out - mu).abs() <= (raw - mu).abs() + 1e-12).all()
