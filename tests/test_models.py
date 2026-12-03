"""The estimators do what their docstrings say."""

import numpy as np
import pandas as pd
import pytest

from t20skill import context, forecast, reliability, state_space, stats, tune
from t20skill.asof import AsOf
from t20skill.config import JOINT, PENALTIES, SPLIT
from t20skill.effects import fit_effects


def test_effects_recover_planted_skill():
    d, rng = AsOf(SPLIT, 2016).df, np.random.default_rng(0)
    tb, tw = (
        pd.Series(rng.normal(0, 0.15, n), index=u)
        for u in (d.batter_pid.unique(), d.bowler_pid.unique())
        for n in [len(u)]
    )
    y = pd.Series(d.batter_pid.map(tb).values - d.bowler_pid.map(tw).values + rng.normal(0, 2, len(d)), index=d.index)
    e = fit_effects(d, y, 2016, 800, 400)
    big = e.bat_n >= e.bat_n.median()
    assert np.corrcoef(e.bat_eff[big], tb.reindex(e.index)[big])[0, 1] > 0.6
    heavy = fit_effects(d, y, 2016, 8000, 4000, role_effect=False)
    light = fit_effects(d, y, 2016, 800, 400, role_effect=False)
    ratio = heavy.bat_eff.abs() / light.bat_eff.abs()
    assert heavy.bat_eff.std() < light.bat_eff.std()
    assert ratio[~big].median() < ratio[big].median()  # a heavier penalty costs small samples more


def test_effects_do_not_depend_on_the_unidentified_constant(monkeypatch):
    from t20skill import effects

    d = context.frame(AsOf(JOINT, 2012))
    a = fit_effects(d, d.x, 2012, 800, 400, 3.0)
    monkeypatch.setattr(effects, "FIXED_PENALTY", 0.1)
    b = fit_effects(d, d.x, 2012, 800, 400, 3.0)
    assert (a.bat_eff - b.bat_eff).abs().max() < 5e-3


def test_bowler_sign():
    """A bowler who concedes less than expected must get a positive effect."""
    d = AsOf(SPLIT, 2012).df
    best = d.bowler_pid.value_counts().index[0]
    e = fit_effects(d, pd.Series(np.where(d.bowler_pid == best, -1.0, 0.0), index=d.index), 2012, 800, 400)
    assert e.bowl_eff[best] == e.bowl_eff.max() > 0


def test_kalman_without_drift_is_ordinary_shrinkage():
    rng = np.random.default_rng(0)
    y, n = rng.normal(size=(5, 4)), rng.integers(50, 200, (5, 4)).astype(float)
    m, P, _ = state_space.kalman(y, n, s2=2.0, tau2=0.01, q=0.0)
    prec = 1 / 0.01 + n.sum(1) / 2.0
    np.testing.assert_allclose(m, (y * n / 2.0).sum(1) / prec)
    np.testing.assert_allclose(P, 1 / prec)


def test_kalman_drift_discounts_old_seasons():
    y, n = np.array([[1.0, 0.0]]), np.array([[200.0, 200.0]])
    still, moving = (state_space.kalman(y, n, 2.0, 0.05, q)[0][0] for q in (0.0, 0.05))
    assert moving < still


def test_shrink_pulls_small_samples_harder():
    n = pd.Series([10.0, 1000.0, 1000.0, 10.0])
    out = stats.shrink(pd.Series([2.0, 2.0, 1.0, 1.0]) * n, n, 2.0)
    assert out[1] > out[0] and out[2] < out[3]


def test_ceiling_matches_known_reliability():
    """Halves = skill + independent noise of equal variance: half r = .5, season reliability = 2/3."""
    rng, n = np.random.default_rng(0), 20000
    skill = rng.normal(size=n)
    H = pd.DataFrame(
        {
            "pid": np.arange(n),
            "a": skill + rng.normal(size=n),
            "b": skill + rng.normal(size=n),
            "side": "bat",
            "season": 2018,
        }
    )
    c = reliability.ceiling(H.iloc[:4000])
    assert c.reliability[0] == pytest.approx(2 / 3, abs=0.04)
    assert c.ceiling_lo[0] < np.sqrt(2 / 3) < c.ceiling_hi[0]


def test_ceiling_counts_players_missing_a_half():
    rng = np.random.default_rng(0)
    H = pd.DataFrame(
        {"pid": range(60), "a": rng.normal(size=60), "b": rng.normal(size=60), "side": "bat", "season": 2018}
    )
    H.loc[:4, "b"] = np.nan
    c = reliability.ceiling(H)
    assert c.n[0] == 55 and c.dropped[0] == 5


def test_stale_cache_is_never_reused(tmp_path, monkeypatch):
    """Changing any input the fit sees must change the cache key, even when the row count does not change."""
    monkeypatch.setattr(context, "USE_CACHE", True)
    a = AsOf(SPLIT, 2010)
    r1 = context.residuals(a, tmp_path)
    assert len(list(tmp_path.iterdir())) == 1
    b = AsOf(SPLIT, 2010)
    b.df = b.df.copy()
    b.df.iloc[0, b.df.columns.get_loc("R")] += 1
    r2 = context.residuals(b, tmp_path)
    assert len(list(tmp_path.iterdir())) == 2 and not r1.equals(r2)
    pd.testing.assert_frame_equal(context.residuals(a, tmp_path), r1)


def test_constant_forecast_scores_zero():
    y = np.arange(50.0)
    assert forecast.skill(np.full(50, 0.1) + np.tile([0, 1e-17], 25), y) == 0.0
    assert forecast.skill(y, y) == pytest.approx(1)


@pytest.mark.realdata
def test_recorded_burn_in_error_reproduces():
    d, p = tune.burn_in(JOINT), PENALTIES["joint"]
    assert tune.mse(d, "x", tune.predictions(d, "x", p["batter"], p["bowler"], JOINT.half_life)) == pytest.approx(
        p["burn_in_mse"], rel=1e-5
    )


def test_a_wide_does_not_move_the_batter_effect():
    d = AsOf(SPLIT, 2012).df.copy()
    star = d.batter_pid.value_counts().index[0]
    wides = d[d.batter_pid == star].index[::3]
    quiet, loud = pd.Series(0.0, index=d.index), pd.Series(0.0, index=d.index)
    loud[wides] = 50.0  # huge residuals on balls the batter did not face
    d.loc[wides, "faced"] = 0
    not_faced = fit_effects(d, loud, 2012, 800, 400).bat_eff[star] - fit_effects(d, quiet, 2012, 800, 400).bat_eff[star]
    d.loc[wides, "faced"] = 1
    faced = fit_effects(d, loud, 2012, 800, 400).bat_eff[star] - fit_effects(d, quiet, 2012, 800, 400).bat_eff[star]
    assert (
        faced > 1.0 and abs(not_faced) < 0.05 * faced
    )  # the rest is leakage through shared season, venue and bowler terms
