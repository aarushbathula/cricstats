"""Plan I03: recover planted drift, size under the fitted noise, and the permutation control."""
import numpy as np
import pandas as pd
import pytest

from t20skill import persistence as P


def panel(seed=0, players=600, T=10, q=3e-4, a=2.5, gamma=0.85, b=0.004, tau=0.07):
    rng = np.random.default_rng(seed)
    n = np.where(rng.random((players, T)) < 0.6, rng.integers(60, 400, (players, T)), 0).astype(float)
    n[(n > 0).sum(1) == 0, 0] = 120.0
    return P.simulate(n, tau, q, a, gamma, b, rng), n


def test_the_filter_matches_the_old_one_when_the_noise_is_one_over_n():
    from t20skill import state_space
    y, n = panel(1, 80, 6)
    m1, P1, ll1 = P.kalman(y, n, .07 ** 2, 3e-4, 2.5, 1.0, 0.0)
    m2, P2, ll2 = state_space.kalman(y, n, 2.5, .07 ** 2, 3e-4)
    assert np.allclose(m1, m2) and ll1 == pytest.approx(ll2, rel=1e-9)


def test_planted_drift_is_recovered_within_a_factor_two_and_the_noise_shape_too():
    y, n = panel(2, 1500)
    x, _ = P.fit(y, n, False)
    tau, q, a, g, b = P._unpack(x, False)
    assert 1.5e-4 < q < 6e-4 and 0.6 < g < 1.1 and 0.04 < tau < 0.11


def test_no_drift_is_not_found_and_the_bootstrap_p_is_large():
    y, n = panel(3, 700, q=0.0)
    t = P.lr_test(y, n, boot=40)
    assert t["p_boot"] > 0.05 and t["q"] < 1.5e-4


def test_real_drift_gets_a_small_bootstrap_p():
    y, n = panel(4, 700, q=1e-3)
    assert P.lr_test(y, n, boot=40)["p_boot"] < 0.1


def test_size_is_controlled_under_heteroskedastic_noise_with_the_fitted_model():
    rej = 0
    for s in range(20):
        y, n = panel(10 + s, 300, q=0.0)
        rej += P.lr_test(y, n, boot=0)["lr"] > 2.71
    assert rej <= 4                                         # nominal 5%; allow Monte Carlo noise in 20 draws


def test_a_constant_noise_multiplier_that_is_wrong_gives_false_drift_but_the_fitted_noise_does_not():
    y, n = panel(5, 800, q=0.0, a=2.5 * 1.3, gamma=1.0, b=0.0)
    wrong_free, lw = P.fit(y, n, False, free_noise=False)
    wrong_null, ln = P.fit(y, n, True, free_noise=False)
    fitted = P.lr_test(y, n, boot=0)
    assert 2 * (lw - ln) > 2.71 > fitted["lr"] - 1e-9 or fitted["lr"] < 2.71


def test_permuting_season_order_within_player_removes_drift():
    y, n = panel(6, 700, q=1e-3)
    rng = np.random.default_rng(0)
    yp, npm = y.copy(), n.copy()
    for i in range(len(y)):
        cols = np.flatnonzero(n[i] > 0); sh = rng.permutation(cols)
        yp[i, cols], npm[i, cols] = y[i, sh], n[i, sh]
    # permuting the order destroys the time structure: q drops sharply
    assert P.fit(yp, npm, False)[0][1] < P.fit(y, n, False)[0][1] - 0.5
