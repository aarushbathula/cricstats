"""The leakage checks must be able to FAIL. Each test plants a real look-ahead leak into the code and requires the corresponding
check in tests/test_leakage.py to raise. (Before this, ten of eleven planted leaks passed the whole suite.)"""

import numpy as np
import pandas as pd
import pytest

from test_leakage import (
    K,
    check_dataset_ignores_the_future,
    check_forecasts_are_forward_chained,
    check_prepare_is_causal,
    check_rating_ignores_the_future,
    check_tuning_is_forward_chained,
    serve,
)  # noqa: F401  (serve is a fixture)
from t20skill import asof, context, features, forecast, tune
from t20skill.config import POOLED, SPLIT

LEAK = pytest.raises(AssertionError)


def test_a_context_model_fitted_on_all_seasons_is_caught(serve, monkeypatch):
    real = context.fit

    def leaky(spec, df):
        full = asof.deliveries(spec.multi_league)
        return real(spec, full[full.fit_ok])

    monkeypatch.setattr(context, "fit", leaky)
    with LEAK:
        check_rating_ignores_the_future(serve, SPLIT)


def test_a_context_model_that_reads_a_shared_cache_is_caught(serve, monkeypatch, tmp_path):
    """The audit's exact failure: a leak hidden because the clean run's fit is reused by the scrambled run."""
    real = context.fit
    monkeypatch.setattr(context, "fit", lambda spec, df: real(spec, asof.deliveries(spec.multi_league).query("fit_ok")))
    monkeypatch.setattr(context, "USE_CACHE", False)
    with LEAK:
        check_rating_ignores_the_future(serve, SPLIT)


def test_history_that_includes_the_target_season_is_caught(serve, monkeypatch):
    real = features.history

    def leaky(h, side, shrunk=True, centre=True):
        full = asof.deliveries(True)
        full = full[full.fit_ok & (full.season <= h.season.max() + 1) & (full.season >= h.season.min())]
        return real(full, side, shrunk, centre)

    monkeypatch.setattr(forecast.features, "history", leaky)
    with LEAK:
        check_dataset_ignores_the_future(serve)


def test_a_fill_taken_over_all_seasons_is_caught():
    def leaky(D):
        D = D.copy()
        D["ss_sd"] = D.ss_sd.fillna(D.ss_sd.max())  # the audit's finding: a maximum over every season
        for c in forecast.GRANULAR + forecast.DRIFT:
            if c not in D:
                D[c] = np.nan
            D[c] = D[c].fillna(D.groupby(["side"])[c].transform("mean")).fillna(0)
        return D

    with LEAK:
        check_prepare_is_causal(leaky)


def test_a_learner_trained_on_the_scored_season_is_caught(monkeypatch):
    real = forecast.fit_predict
    monkeypatch.setattr(
        forecast,
        "fit_predict",
        lambda name, p, train, test, cols, target: real(name, p, pd.concat([train, test]), test, cols, target),
    )
    with LEAK:
        check_forecasts_are_forward_chained("ols", 2017)


def test_a_search_scored_on_the_scored_season_is_caught(monkeypatch):
    """Settings picked on season s (instead of s-2 and s-1) change with season s's outcomes."""
    real = forecast.skill
    calls = {"n": 0}

    def peek(prediction, outcome):
        return real(prediction, outcome)

    monkeypatch.setattr(forecast, "GRID", {**forecast.GRID, "ridge": [dict(alpha=a) for a in (0.01, 1e5)]})
    real_chained = forecast.chained

    def leaky(D, name, cols, target="y_runs"):
        out, chosen = real_chained(D, name, cols, target)
        for s in sorted(D.season.unique()):
            if s >= 2017:
                g = D[D.season == s]
                if len(g) and name != "ols":
                    scores = [
                        real(forecast.fit_predict(name, q, D[D.season < s], g, cols, target), g[target])
                        for q in forecast.GRID[name]
                    ]
                    chosen.loc[chosen.season == s, "setting"] = str(forecast.GRID[name][int(np.argmax(scores))])
        return out, chosen

    D, cols = __import__("test_leakage").fake_rows()
    D2 = D.copy()
    m = D.season == 2019
    D2.loc[m, "y_runs"] = -D.loc[m, "y_runs"].values * 3
    _, c1 = leaky(D, "ridge", cols)
    _, c2 = leaky(D2, "ridge", cols)
    honest1, honest2 = real_chained(D, "ridge", cols)[1], real_chained(D2, "ridge", cols)[1]
    pd.testing.assert_frame_equal(honest1[honest1.season <= 2019], honest2[honest2.season <= 2019])
    with LEAK:
        pd.testing.assert_frame_equal(c1[c1.season == 2019], c2[c2.season == 2019])


def test_tuning_that_uses_the_test_folds_mean_is_caught():
    from t20skill.effects import fit_effects

    def leaky(d, target, batter, bowler, half_life):
        out = {}
        for s in tune.FOLDS:
            train, test = d[d.season < s], d[d.season == s]
            e = fit_effects(train, train[target], s - 1, batter, bowler, half_life)
            out[s] = (
                test.groupby("phase")[target].transform("mean").values
                + test.batter_pid.map(e.bat_eff).fillna(0).values
                - test.bowler_pid.map(e.bowl_eff).fillna(0).values
            )
        return out

    with LEAK:
        check_tuning_is_forward_chained(leaky)
