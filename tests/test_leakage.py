"""No forecast may depend on anything dated on or after its cutoff.

Method: scramble everything dated from the cutoff on, recompute, and require identical output. Each check also has a power
assertion (scrambling something the computation IS allowed to see must change the output), and tests/test_guards.py plants real
leaks into the code and requires these checks to fail. The residual cache is off in every synthetic-world test (conftest), so a
clean run and a scrambled run can never read the same fitted model."""

import numpy as np
import pandas as pd
import pytest

from t20skill import asof, context, features, forecast, ingest, state_space, tune
from t20skill.asof import AsOf
from t20skill.config import CUTOFF_DAY, JOINT, POOLED, SPECS, SPLIT
from t20skill.effects import player_effects

OUTCOMES = ["R", "W", "runs_bat"]
STATE = [
    "rem_runs",
    "balls_left",
    "wkts_before",
    "runs_before",
    "need",
    "rrr",
    "crr",
    "over",
    "ball_in_over",
    "phase",
    "is_chase",
    "legal",
    "faced",
    "bat_pos",
    "is_boundary",
    "bat_won",
    "legal_before",
    "innings",
    "ball_idx",
]
IDENTITY = ["batter_pid", "bowler_pid", "non_striker_pid", "venue_c", "bat_team", "league_code", "out_pid", "out_kind"]
SCRAMBLE = OUTCOMES + STATE + IDENTITY  # everything about a delivery except when it was played
K = 2016


def scrambled(d, when, cols=SCRAMBLE, seed=0):
    d, m, rng = d.copy(), (d.date >= when).values, np.random.default_rng(seed)
    assert m.any(), "nothing to scramble"
    for c in cols:
        if c in d:
            d.loc[m, c] = rng.permutation(d.loc[m, c].values)
    return d


@pytest.fixture
def serve(monkeypatch):
    """serve(when, cols): from now on both delivery tables are scrambled from `when`. serve(None) restores them."""
    real = {n: asof.table(n) for n in ("ipl", "all_leagues", "matches")}

    def set_to(when, cols=SCRAMBLE):
        tabs = dict(real)
        if when is not None:
            for n in ("ipl", "all_leagues"):
                tabs[n] = scrambled(real[n], when, cols)
        fake = lambda n: tabs[n]
        fake.cache_clear = lambda: None
        monkeypatch.setattr(asof, "table", fake)

    return set_to


def rating(spec, k):
    return player_effects(spec, context.frame(AsOf(spec, k)), k)


# ---- the checks (also used, with planted leaks, by tests/test_guards.py) -------------------------------------------------


def check_rating_ignores_the_future(serve, spec):
    serve(None)
    a = rating(spec, K)
    serve(asof.cutoff(K + 1, spec.multi_league))
    b = rating(spec, K)
    pd.testing.assert_frame_equal(a, b)
    serve(asof.cutoff(K, spec.multi_league))
    c = rating(spec, K)  # power: scrambling visible data must matter
    assert not a.index.equals(c.index) or not np.allclose(
        a.bat_eff.dropna().values, c.bat_eff.reindex(a.index).dropna().values, atol=1e-9
    )


def check_dataset_ignores_the_future(serve, s=K + 1):
    serve(None)
    a = forecast.build([s])[0].set_index(["pid", "side"])
    serve(asof.cutoff(s, True), SCRAMBLE)
    b = forecast.build([s])[0].set_index(["pid", "side"])
    common = a.index.intersection(b.index)
    assert len(common) >= 15, "too few players in common to compare"
    cols = [c for c in forecast.BASE + forecast.GRANULAR + forecast.DRIFT if c in a]
    pd.testing.assert_frame_equal(a.loc[common, cols], b.loc[common, cols])
    serve(asof.cutoff(s - 1, True), SCRAMBLE)
    c = forecast.build([s])[0].set_index(["pid", "side"])  # power
    common = a.index.intersection(c.index)
    assert not np.allclose(a.loc[common, "runs_all"], c.loc[common, "runs_all"])


def fake_rows(seed=0, n=40):
    rng, cols, rows = (
        np.random.default_rng(seed),
        list(dict.fromkeys(forecast.BASE + forecast.GRANULAR + forecast.DRIFT)),
        [],
    )
    for side in ("bat", "bowl"):
        for s in range(2012, 2022):
            X = pd.DataFrame(rng.normal(size=(n, len(cols))), columns=cols)
            y = 0.3 * X.effect_pooled + 0.2 * X.form_10_matches + rng.normal(0, 1, n)
            rows.append(X.assign(y_runs=y, y_wk=rng.normal(size=n), y_full=y, side=side, season=s, pid=np.arange(n)))
    return pd.concat(rows, ignore_index=True), cols


def check_prepare_is_causal(prepare):
    """Whatever happens in later seasons, earlier seasons' predictors do not change."""
    D, cols = fake_rows()
    D.loc[rng_mask(D), "ss_sd"] = np.nan
    D2, later = D.copy(), D.season > 2016
    rng = np.random.default_rng(5)
    for c in cols + ["y_runs", "y_wk", "y_full"]:
        D2.loc[later, c] = rng.normal(5, 3, later.sum())
    D2.loc[later & (rng.random(len(D2)) < 0.1), "ss_sd"] = np.nan
    a, b = prepare(D), prepare(D2)
    early = (D.season <= 2016).values
    pd.testing.assert_frame_equal(a[early][cols].reset_index(drop=True), b[early][cols].reset_index(drop=True))


def rng_mask(D):
    return np.random.default_rng(3).random(len(D)) < 0.2


def check_forecasts_are_forward_chained(model, s, fit_predict=None):
    """Season s's outcomes may move neither its own predictions nor the settings chosen for it."""
    D, cols = fake_rows()
    D2, m = D.copy(), D.season == s
    D2.loc[m, "y_runs"] = np.random.default_rng(1).normal(0, 5, m.sum())
    (p1, c1), (p2, c2) = forecast.chained(D, model, cols), forecast.chained(D2, model, cols)
    upto = (D.season <= s).values
    np.testing.assert_allclose(p1[upto], p2[upto], rtol=1e-12, equal_nan=True)
    pd.testing.assert_frame_equal(c1[c1.season <= s], c2[c2.season <= s])
    assert not np.allclose(p1[~upto], p2[~upto])


def check_tuning_is_forward_chained(predictions):
    d = tune.burn_in(JOINT)
    d2, m = d.copy(), d.season == 2012
    d2.loc[m, "x"] = d2.loc[m, "x"].sample(frac=1, random_state=0).values * 2 + 1
    a, b = (predictions(v, "x", 800, 400, 3.0) for v in (d, d2))
    np.testing.assert_allclose(
        a[2012], b[2012], rtol=1e-12
    )  # fold 2012's own outcomes change nothing about its predictions
    d3 = d.copy()
    d3.loc[d3.season == 2011, "x"] += np.random.default_rng(0).normal(0, 1, (d3.season == 2011).sum())
    c = predictions(d3, "x", 800, 400, 3.0)
    assert not np.allclose(a[2012], c[2012])  # power: earlier seasons do matter


# ---- the window ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("spec", SPECS.values(), ids=SPECS)
@pytest.mark.parametrize("k", [2010, 2014, 2018])
def test_window_ends_before_cutoff(spec, k):
    a = AsOf(spec, k)
    assert a.df.season.max() <= k and a.df.date.max() < asof.cutoff(k + 1, spec.multi_league)


@pytest.mark.parametrize("k", [2013, 2017])
def test_pooled_window_ends_before_the_cutoff_day_not_the_season(k):
    """Other leagues are played between the two, so this is where a leak would hide."""
    d = asof.table("all_leagues")
    gap = d[(d.date >= CUTOFF_DAY[k + 1]) & (d.date < asof.cutoff(k + 1, False))]
    assert len(gap) > 1000
    assert AsOf(POOLED, k).df.date.max() < CUTOFF_DAY[k + 1]


@pytest.mark.parametrize("how", ["relabelled", "redated"])
def test_window_rejects_a_row_past_the_cutoff(monkeypatch, how):
    d, tabs = asof.table("ipl").copy(), {"matches": asof.table("matches")}
    if how == "relabelled":  # a future row mislabelled into the window
        d.loc[d[(d.season == K + 1) & d.fit_ok].index[0], "season"] = K
    else:
        d.loc[d[(d.season == K) & d.fit_ok].index[-1], "date"] = asof.cutoff(K + 1, False)
    tabs["ipl"] = d
    fake = lambda n: tabs[n]
    fake.cache_clear = lambda: None
    monkeypatch.setattr(asof, "table", fake)
    with pytest.raises(AssertionError, match="lookahead"):
        AsOf(SPLIT, K)


def test_pooled_window_rejects_a_row_past_the_cutoff_day(monkeypatch):
    d, tabs = asof.table("all_leagues").copy(), {"matches": asof.table("matches")}
    i = d[(d.season == K) & d.fit_ok & (d.league != "ipl")].index[-1]
    d.loc[i, "date"] = CUTOFF_DAY[K + 1]
    tabs["all_leagues"] = d
    fake = lambda n: tabs[n]
    fake.cache_clear = lambda: None
    monkeypatch.setattr(asof, "table", fake)
    with pytest.raises(AssertionError, match="lookahead"):
        AsOf(POOLED, K)


def test_a_missing_cutoff_day_is_an_error_not_a_silent_fallback():
    m = asof.table("matches").copy()
    later = m.iloc[:1].assign(season=2028, date=pd.Timestamp("2028-04-01"))
    with pytest.raises(ValueError, match="cutoff"):
        ingest.cutoffs(pd.concat([m, later]))


def test_season_label_is_the_date_window():
    cut = ingest.cutoffs(asof.table("matches"))
    for n in ("ipl", "all_leagues"):
        d = asof.table(n)
        assert (ingest.bucket(d.date, cut) == d.season.values).all()


def test_the_pinned_cutoff_days_are_the_published_auction_days():
    """Literals, not read back from the code: the test cannot agree with a wrong date."""
    assert CUTOFF_DAY[2013].date().isoformat() == "2013-02-03" and CUTOFF_DAY[2023].date().isoformat() == "2022-12-23"
    assert CUTOFF_DAY[2027].date().isoformat() == "2026-12-16"
    assert CUTOFF_DAY[2026].date().isoformat() == "2025-12-16" and CUTOFF_DAY[2019].date().isoformat() == "2018-12-18"


def test_context_model_sees_no_identity():
    banned = {
        "batter_pid",
        "bowler_pid",
        "non_striker_pid",
        "season",
        "venue_c",
        "bat_team",
        "match_id",
        "date",
        "R",
        "W",
        "runs_bat",
    }
    assert not any(banned & set(s.features) for s in SPECS.values())


def test_asof_frame_is_a_copy_and_the_tables_are_not_mutated():
    before = asof.table("ipl").copy()
    a = AsOf(SPLIT, K)
    a.df.loc[a.df.index[:5], "R"] = 99
    pd.testing.assert_frame_equal(before, asof.table("ipl"))


# ---- ratings and forecasts -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("spec", SPECS.values(), ids=SPECS)
def test_rating_ignores_everything_after_the_cutoff(serve, spec):
    check_rating_ignores_the_future(serve, spec)


def test_granular_features_and_drift_ignore_everything_after_the_cutoff(serve):
    def run(side):
        d = features.demeaned(context.frame(AsOf(POOLED, K)))
        return features.granular(d, K, side), state_space.forecast(d, side)

    for side in ("bat", "bowl"):
        serve(None)
        g1, (s1, p1) = run(side)
        serve(asof.cutoff(K + 1, True))
        g2, (s2, p2) = run(side)
        pd.testing.assert_frame_equal(g1, g2)
        pd.testing.assert_frame_equal(s1, s2)
        assert p1 == p2
        serve(asof.cutoff(K, True))  # power: scrambling visible data must matter
        g3, (s3, _) = run(side)
        players = g1.index.intersection(g3.index).intersection(s3.index)
        assert len(players) >= 15, "too few players in common to compare"
        assert not np.allclose(g1.loc[players, "form_season"], g3.loc[players, "form_season"], equal_nan=True)
        assert not np.allclose(s1.loc[players, "ss_mean"], s3.loc[players, "ss_mean"])


def test_dataset_predictors_ignore_everything_after_the_cutoff(serve):
    check_dataset_ignores_the_future(serve)


def test_dataset_targets_do_depend_on_the_target_season(serve):
    s = K + 1
    serve(None)
    a = forecast.build([s])[0].set_index(["pid", "side"])
    serve(asof.cutoff(s, True), OUTCOMES)
    b = forecast.build([s])[0].set_index(["pid", "side"])
    assert not np.allclose(a.y_runs, b.y_runs)


def test_prepare_is_causal():
    check_prepare_is_causal(forecast.prepare)


def test_prepare_leaves_no_missing_values():
    D, cols = fake_rows()
    D.loc[::7, "ss_sd"] = np.nan
    D.loc[::5, "pos_mean"] = np.nan
    assert not forecast.prepare(D)[cols].isna().any().any()


@pytest.mark.parametrize("model", ["ols", "ridge", "forest", "boosting"])
@pytest.mark.parametrize("s", [2017, 2019])
def test_forecasts_and_search_are_forward_chained(model, s, monkeypatch):
    for name in ("forest", "boosting"):  # two settings are enough to show the search is forward-chained
        monkeypatch.setitem(forecast.GRID, name, forecast.GRID[name][:: len(forecast.GRID[name]) - 1])
    check_forecasts_are_forward_chained(model, s)


# ---- tuning ------------------------------------------------------------------------------------------------------------


def test_tuning_ignores_everything_after_burn_in(serve):
    serve(None)
    d1 = tune.burn_in(JOINT)
    serve(asof.cutoff(2013, False))
    d2 = tune.burn_in(JOINT)
    pd.testing.assert_frame_equal(d1, d2)
    assert max(tune.FOLDS) <= d1.season.max() == 2012


def test_tuning_folds_are_forward_chained():
    check_tuning_is_forward_chained(tune.predictions)
