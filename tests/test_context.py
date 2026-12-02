"""The context model and the wicket value."""
import numpy as np
import pandas as pd
import pytest

from t20skill import context, runvalue
from t20skill.asof import AsOf
from t20skill.config import POOLED, SPLIT


@pytest.fixture(scope="module")
def fitted(root):
    import os
    os.chdir(root)
    from t20skill import asof
    asof.table.cache_clear()
    a = AsOf(POOLED, 2015)
    return a, context.fit(POOLED, a.df)


def test_wicket_value_is_positive_at_every_wicket_count(fitted):
    a, m = fitted
    V = pd.Series(runvalue.wicket_value(m["remaining"], a.df, True), index=a.df.index)
    by = V.groupby(a.df.wkts_before.clip(0, 9)).mean()
    assert (by > 0).all(), by                                   # the old model valued nine-down wickets at exactly zero


def test_wicket_value_never_negative_and_zero_only_when_nothing_left(fitted):
    a, m = fitted
    V = runvalue.wicket_value(m["remaining"], a.df, True)
    assert (V >= 0).all()
    assert (V == 0).mean() < 0.05


def test_remaining_runs_are_monotone_in_wickets_and_balls(fitted):
    a, m = fitted
    par, n = m["remaining"], 200
    league = np.full(n, 3)
    for w in range(0, 10):
        lo = runvalue.remaining(par, np.full(n, 70), np.full(n, w + 1), np.full(n, np.inf), league)
        hi = runvalue.remaining(par, np.full(n, 70), np.full(n, w), np.full(n, np.inf), league)
        assert (lo <= hi + 1e-9).all()
    for b in range(1, 120):
        assert (runvalue.remaining(par, np.full(n, b + 1), np.full(n, 4), np.full(n, np.inf), league)
                >= runvalue.remaining(par, np.full(n, b), np.full(n, 4), np.full(n, np.inf), league) - 1e-9).all()


def test_ten_down_is_worth_nothing(fitted):
    a, m = fitted
    assert (runvalue.remaining(m["remaining"], np.arange(1, 121), np.full(120, 10), np.full(120, np.inf)) == 0).all()


def test_chase_value_is_capped_by_the_target(fitted):
    a, m = fitted
    c = a.df[(a.df.is_chase == 1) & (a.df.need.between(1, 3))]
    if len(c) == 0:
        pytest.skip("no near-won chases in this synthetic world")
    V = runvalue.wicket_value(m["remaining"], c, True)
    assert V.max() <= 3.5                                       # a wicket cannot cost more runs than are left to win
    u = runvalue.remaining(m["remaining"], np.full(50, 60), np.full(50, 2), np.full(50, 3.0), np.full(50, 3))
    assert (u <= 3.0 + 1e-9).all()


def test_cache_key_changes_with_the_code(monkeypatch):
    a = AsOf(SPLIT, 2010)
    k1 = context.digest(SPLIT, a.df)
    monkeypatch.setattr(context, "code_hash", lambda: "another version of predict()")
    assert context.digest(SPLIT, a.df) != k1


def test_early_stopping_is_explicit():
    assert context.TREES["early_stopping"] is False and runvalue.WP_ITER["early_stopping"] is False


def test_cache_can_be_switched_off(tmp_path, monkeypatch):
    monkeypatch.setattr(context, "USE_CACHE", False)
    context.residuals(AsOf(SPLIT, 2010), tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_residual_wicket_term_has_the_right_sign(fitted):
    """x = (R - E[R]) - V (W - E[W]): a wicket on a ball with a positive V lowers the batting side's value."""
    a, m = fitted
    r = context.predict(POOLED, m, a.df)
    took = a.df.W.values == 1
    assert r.x[took & (r.V.values > 1)].mean() < (a.df.R.values - r.er.values)[took & (r.V.values > 1)].mean()
