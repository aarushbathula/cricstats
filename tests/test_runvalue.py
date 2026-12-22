"""The resource function and win-probability model."""

import numpy as np
import pandas as pd
import pytest

from t20skill import runvalue as RV


def toy(n=60_000, seed=0):
    """First-innings states generated from a known resource function, plus noise."""
    rng = np.random.default_rng(seed)
    b, w = rng.integers(1, 121, n), rng.integers(0, 10, n)
    truth = RV.resource(
        b,
        w,
        np.zeros(n, int),
        dict(
            z0=np.array([270, 230, 190, 160, 120, 90, 60, 40, 25, 15.0]),
            k0=np.array([2.2, 2.2, 2.1, 2.0, 2.0, 1.9, 1.8, 1.7, 1.5, 1.2]),
            m=np.ones(8),
        ),
    )
    return pd.DataFrame(
        dict(
            is_chase=0,
            balls_left=b,
            wkts_before=w,
            rem_runs=truth + rng.normal(0, 10, n),
            need=np.nan,
            legal=1,
            league_code=0,
        )
    ), truth


def test_the_fit_recovers_a_planted_resource_function():
    d, truth = toy()
    par = RV.fit_remaining(d, False)
    est = RV.resource(d.balls_left.values, d.wkts_before.values, np.zeros(len(d), int), par)
    assert np.sqrt(np.mean((est - truth) ** 2)) < 2.0


def test_the_wicket_value_is_positive_and_largest_when_the_innings_has_most_to_lose():
    d, _ = toy()
    par = RV.fit_remaining(d, False)
    V = RV.wicket_value(par, d, False)
    assert (V >= 0).all() and V[d.wkts_before.values == 9].mean() > 3
    early = V[(d.wkts_before.values == 1) & (d.balls_left.values > 100)].mean()
    late = V[(d.wkts_before.values == 1) & (d.balls_left.values < 10)].mean()
    assert early > late


def test_a_league_without_history_gets_the_neutral_multiplier_and_the_others_are_unchanged():
    d, _ = toy(20_000)
    d["league_code"] = np.arange(len(d)) % 4  # 0..3
    seen = RV.fit_remaining(d[d.league_code != 2], True)  # league 2 has no innings to learn from, league 3 does
    assert seen["m"][2] == 1.0 and (seen["m"][4:] == 1.0).all()
    assert seen["m"][3] == pytest.approx(1.0, abs=0.02) and seen["m"][3] != 1.0


def test_a_chase_value_never_exceeds_the_runs_needed():
    d, _ = toy(5000)
    par = RV.fit_remaining(d, False)
    need = np.full(300, 4.0)
    u = RV.remaining(par, np.full(300, 90), np.full(300, 1), need)
    assert (u <= 4.0 + 1e-9).all() and (u > 1.0).all()


def test_the_gamma_cap_matches_a_simulation():
    rng = np.random.default_rng(1)
    par = dict(z0=np.array([100.0] * 10), k0=np.array([1.5] * 10), m=np.ones(8), phi=4.0)
    z = RV.resource(np.array([60]), np.array([0]), np.array([0]), par)[0]
    draws = rng.gamma(z / 4.0, 4.0, 400_000)
    assert RV.remaining(par, np.array([60]), np.array([0]), np.array([50.0]))[0] == pytest.approx(
        np.minimum(draws, 50).mean(), rel=0.01
    )


def test_a_permuted_wicket_column_destroys_the_value_of_a_wicket():
    d, _ = toy()
    d = d.assign(wkts_before=np.random.default_rng(2).permutation(d.wkts_before.values))
    par = RV.fit_remaining(d, False)
    V = RV.wicket_value(par, d, False)
    assert (
        V[d.wkts_before.values < 9].mean() < 0.5
    )  # the ninth wicket is worth the whole remaining resource by construction
