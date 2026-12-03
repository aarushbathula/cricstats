"""Mutation-killing tests, group "leak": look-ahead leaks first, then the survivors in forecast, features, asof and tune.

mutant -> test (a mutant marked EQUIV is behaviourally identical to the code; its test, if any, only pins the invariant)
  rp14  repeatability.season fitted one season late        test_repeatability_season_ignores_the_following_season
  rf16  repeat_fair pairs from the model one season later  test_repeat_fair_pairs_ignore_the_following_season
  ps18  persistence panel one season ahead                 test_persistence_panel_ignores_the_following_season
  mc03  marcel context model fitted through target season  test_marcel_history_ignores_the_target_season
  mc02  marcel history window includes target season       EQUIV (history_sums reads an as-of-(s-1) frame); test_marcel_history_lags_are_positive
  mc07  marcel ballast scored on the scored season         test_marcel_ballast_is_chosen_on_the_two_earlier_seasons_only
  cb04  calibration forecast matched to its own season      test_calibration_matches_a_forecast_to_the_following_season
  dp09  dependence batter effect fitted on the season       test_dependence_pre_season_covariates_ignore_the_analysed_season
  dp10  dependence boundary rate window includes season     EQUIV (frame is as of s-1, which has no season s)
  ds11  dismissal H2 predictor includes target season       test_dismissal_predictors_ignore_the_target_season
  fc10  granular fill = mean of selected players            test_forecast_fills_missing_granular_with_the_asof_population_mean
  fc11  forecast history window includes a future season    EQUIV (pooled is the as-of-k frame; no season k+1 rows exist)
  ft01  history centred by season only                      test_history_centres_within_league_and_season
  ft02  history centring off                                test_history_centres_within_league_and_season
  ft03  bowler sign flipped in features                     test_history_signs_a_good_bowler_positive
  ft04  dot sign                                            test_history_hand_values_batting / _bowling
  ft05  wicket sign                                         test_history_hand_values_batting / _bowling
  ft06  wides counted as balls faced                        test_history_hand_values_batting
  ft07  shrunk flag inverted                                test_history_shrinkage_flag
  ft08  demeaned no-op                                      test_demeaned_centres_each_league_season_phase_and_weights_deliveries
  ft09  demeaned drops phase                                same
  ft10  delivery weight ignores league                      same
  ft11, ft12  recent window 4 / 2 seasons                   test_granular_recent_window_is_three_seasons
  ft13  form_season is the season before                    test_granular_form_season_is_the_cutoff_season
  ft14  last 10 matches become the first 10                 test_granular_form_10_is_the_latest_ten_matches
  ft15, ft22, ft23  sign of career / phase / dot            test_granular_good_players_score_positive_for_both_sides
  ft16  pos_top counts 4                                    test_granular_batting_position_features
  ft17, ft18, ft19  targets sign / y_wk / wides             test_targets_by_hand
  ft20  granular noise variance unweighted                  test_granular_noise_variance_is_delivery_weighted
  ft21  phase share not normalised                          test_granular_phase_shares_sum_to_one
  ft24  dot = single                                        test_history_hand_values_batting / _bowling
  fc01, fc02  prepare demeans targets only                  test_prepare_centres_targets_not_predictors
  fc05  worst setting chosen                                test_search_picks_a_well_penalised_ridge_on_a_strong_signal
  fc06  search folds from all seasons                       EQUIV (v < s, so train[season<v] == g[season<v])
  fc08  effect fill = max                                   test_dataset_newcomers_get_neutral_values
  fc09  unseen fill zero                                    test_dataset_unseen_players_get_the_asof_mean_history
  fc12  history window of two seasons                       test_dataset_history_window_is_the_last_three_seasons
  fc14  targets include the previous season                 test_dataset_target_is_the_target_season_only
  fc15  eligibility floor removed                           test_dataset_target_is_the_target_season_only
  fc17  group labels swapped                                test_dataset_groups_follow_prior_ipl_deliveries
  fc18  ss_mean fill = max                                  test_dataset_newcomers_get_neutral_values
  fc20  OLS without intercept                               test_ols_has_an_intercept
  fc22  halves alignment                                    EQUIV
  ao02  AsOf keeps non-fit_ok matches                       test_asof_drops_matches_that_are_not_fit_ok
  tn03  tuning prediction bowler sign                       test_tuning_prediction_credits_the_bowler_with_the_right_sign
"""

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

import synthetic
from t20skill import (
    asof,
    calibration,
    context,
    dependence,
    dismissal,
    features,
    forecast,
    marcel,
    persistence,
    repeat_fair,
    repeatability,
    stats,
    tune,
)
from t20skill.asof import AsOf
from t20skill.config import JOINT, MIN_TARGET_DELIVERIES, NEWCOMER_DELIVERIES, OTHER_LEAGUE_WEIGHT, POOLED, SPLIT
from t20skill.effects import fit_effects
from test_leakage import SCRAMBLE, serve  # noqa: F401  (serve is a fixture)

OUTCOMES = ["R", "W", "runs_bat"]


@pytest.fixture(autouse=True, scope="module")
def _fit_memo():
    """In-memory memo of the context fit, keyed on a hash of the WHOLE as-of frame and the spec: the same data is fitted once per
    module, any changed or scrambled value is a different key, so a clean run and a scrambled run can never share a fit."""
    mp, memo, real = pytest.MonkeyPatch(), {}, context.residuals

    def residuals(a, cache=None):
        key = (a.spec, len(a.df), pd.util.hash_pandas_object(a.df, index=True).values.tobytes())
        if key not in memo:
            memo[key] = real(a, cache)
        return memo[key]

    mp.setattr(context, "residuals", residuals)
    yield
    mp.undo()


# ============================================================== look-ahead leaks: run on the synthetic world, scramble the future


def test_repeatability_season_ignores_the_following_season(serve):
    """rp14: season(spec, k, s) is season s seen through the model fitted as of k; nothing dated after k may enter that fit."""
    serve(None)
    a = repeatability.season(SPLIT, 2013, 2013)
    serve(asof.cutoff(2014, False))
    b = repeatability.season(SPLIT, 2013, 2013)
    assert len(a) > 5000
    assert_frame_equal(a, b)
    serve(asof.cutoff(2013, False))
    c = repeatability.season(SPLIT, 2013, 2013)  # power: the model does see its own season
    assert not np.allclose(a.xr.values, c.xr.reindex(a.index).values, equal_nan=True)


def test_repeat_fair_pairs_ignore_the_following_season(serve, monkeypatch):
    """rf16: both samples of a pair come from the model fitted as of the later season."""
    monkeypatch.setattr(repeat_fair, "MIN_BALLS", 30)  # the synthetic world is small
    serve(None)
    a = repeat_fair.build_pairs(lag=1, cost=0.3, first=2013, last=2014)
    serve(asof.cutoff(2015, True))
    b = repeat_fair.build_pairs(lag=1, cost=0.3, first=2013, last=2014)
    assert len(a) > 20
    assert_frame_equal(a, b)
    serve(asof.cutoff(2014, True))
    c = repeat_fair.build_pairs(lag=1, cost=0.3, first=2013, last=2014)
    assert not np.allclose(
        a.runs_residual_B.values, c.runs_residual_B.reindex(range(len(a))).values, equal_nan=True
    ) or len(a) != len(c)


@pytest.mark.parametrize("side", ["bat", "bowl"])
def test_persistence_panel_ignores_the_following_season(serve, side):
    """ps18: the panel at cutoff k holds seasons <= k only, built from a model fitted as of k."""
    serve(None)
    y1, n1, i1 = persistence.panel_at(2014, side)
    serve(asof.cutoff(2015, True))
    y2, n2, i2 = persistence.panel_at(2014, side)
    assert n1.shape[1] == 2014 - 2008 + 1  # one column per season 2008..2014, none for 2015
    np.testing.assert_array_equal(n1, n2)
    np.testing.assert_allclose(y1, y2)
    assert list(i1) == list(i2)


def test_marcel_history_ignores_the_target_season(serve):
    """mc03: the residuals behind target season s's history come from the model fitted as of s-1."""
    serve(None)
    a = marcel.history_sums([2014])
    serve(asof.cutoff(2014, True))
    b = marcel.history_sums([2014])
    assert len(a) > 100 and a.lag.min() == 1
    assert_frame_equal(a, b)
    serve(asof.cutoff(2013, True))
    c = marcel.history_sums([2014])  # power
    assert not np.allclose(
        a.sort_values(["side", "pid", "j"]).xr.values[:50], c.sort_values(["side", "pid", "j"]).xr.values[:50]
    ) or len(a) != len(c)


def test_marcel_history_lags_are_positive():
    """mc02 (equivalent mutant) invariant: only seasons strictly before the target enter the history."""
    H = marcel.history_sums([2014, 2015], back=3)
    assert (H.j < H.tgt).all() and H.lag.between(1, 3).all()


def _fake_marcel(seed=0, n=160, seasons=range(2013, 2021)):
    """Players of very different workloads, so that different ballast values rank players differently."""
    rng = np.random.default_rng(seed)
    skill, balls = rng.normal(0, 0.08, n), rng.integers(20, 700, n).astype(float)
    hist, tg = [], []
    for s in seasons:
        for p in range(n):
            tg.append(dict(side="bat", season=s, pid=p, y_runs=skill[p] + rng.normal(0, 0.1), y_wk=0.0, y_full=0.0))
            for lag in (1, 2, 3):
                w = balls[p] * rng.uniform(0.5, 1.5)
                hist.append(
                    dict(
                        tgt=s,
                        side="bat",
                        pid=p,
                        j=s - lag,
                        lag=lag,
                        w=w,
                        xr=w * (skill[p] + rng.normal(0, 0.3)),
                        wk=0.0,
                        x=0.0,
                    )
                )
    return pd.DataFrame(tg), pd.DataFrame(hist)


def test_marcel_ballast_is_chosen_on_the_two_earlier_seasons_only():
    """mc07: N0 for season s is picked on seasons s-2 and s-1. Hand the scored season a y that is exactly the forecast of a
    different N0 (so that N0 would win if season s were consulted); the choice must not move."""
    D, H = _fake_marcel()
    w = marcel.WEIGHTS["5/4/3"]
    _, base = marcel.marcel(D, H, w)
    moved = 0
    for s in range(2015, 2021):
        other = [n for n in marcel.N0_GRID if n != base[("bat", s)]]
        for n0 in other:
            D2 = D.copy()
            m = D2.season == s
            f = marcel.attach(D2, H, w, {k: n0 for k in D2.groupby(["side", "season"]).groups}, "xr")
            D2.loc[m, "y_runs"] = f[m].values
            _, c2 = marcel.marcel(D2, H, w)
            assert c2[("bat", s)] == base[("bat", s)], (s, n0)
            moved += any(c2[("bat", t)] != base[("bat", t)] for t in range(s + 1, 2021))
    assert moved > 0  # power: the scored season does feed LATER choices


def test_calibration_matches_a_forecast_to_the_following_season():
    """cb04: a forecast fitted as of k predicts season k+1."""
    E = pd.DataFrame(dict(side="bat", season=[2019, 2019], pid=[1, 2], y_runs=[0.1, -0.1], n=[300, 300]))
    row = lambda k, pid, mean: dict(
        k=k, side="bat", pid=pid, mean=mean, level_var=0.01, tau=0.07, q=3e-4, a=2.5, gamma=1.0, b=0.0
    )
    F = pd.DataFrame(
        [
            row(2018, 1, 0.05),
            row(2018, 2, -0.05),
            row(2019, 1, 9.0),
            row(2019, 2, -9.0),
            row(2017, 1, 7.0),
            row(2017, 2, -7.0),
        ]
    )
    M = calibration.predictive(E, F)
    assert M["mean"].tolist() == [0.05, -0.05] and M.level_var.tolist() == [0.01, 0.01]
    assert M.mu.tolist() == [0.05, -0.05]  # centred within the season
    assert np.isclose(M.sd.iloc[0], np.sqrt(0.01 + persistence.noise_var(300.0, 2.5, 1.0, 0.0)))


def test_dependence_pre_season_covariates_ignore_the_analysed_season(serve):
    """dp09 (and dp10): the batter effect and the boundary/dismissal rates come from seasons before the analysed one. The analysed
    season's own outcomes are scrambled (who played and the state stay put, so rows line up): the covariates must not move."""
    cols = ["beff", "bowl_eff", "bbnd", "bwk", "grp", "bf"]
    serve(None)
    a = dependence.build(seasons=[2014])
    serve(asof.cutoff(2014, True), OUTCOMES)
    b = dependence.build(seasons=[2014])
    assert len(a) > 3000 and len(a) == len(b)
    assert_frame_equal(a[cols], b[cols])
    assert a.beff.abs().max() > 0 and a.bbnd.nunique() > 20  # not a vacuous comparison
    assert not np.allclose(a.e_runs.values, b.e_runs.values)  # the analysed outcomes themselves do differ


def test_dismissal_predictors_ignore_the_target_season():
    """ds11: predictors for season s use s-3..s-1; the target season's wickets move y but never a or b."""
    rng = np.random.default_rng(0)
    rows = []
    for s in range(2014, 2019):
        for b in range(40):
            for i in range(120):
                rows.append(
                    dict(
                        bowler_pid=b,
                        season=s,
                        legal=1,
                        W=int(rng.random() < 0.05 + 0.02 * (b % 4)),
                        out_kind=rng.choice(["bowled", "lbw", "caught", "run out"], p=[0.2, 0.1, 0.6, 0.1]),
                    )
                )
    d = pd.DataFrame(rows)
    d["W"] = d.W.where(d.out_kind != "run out", 0)
    a = dismissal.forecast_panel(d, seasons=[2018])
    d2 = d.copy()
    m = d2.season == 2018
    d2.loc[m, "W"] = 1 - d2.loc[m, "W"]  # invert every wicket of the target season
    d2.loc[m, "out_kind"] = np.where(d2.loc[m, "out_kind"] == "caught", "bowled", "caught")
    b = dismissal.forecast_panel(d2, seasons=[2018])
    assert len(a) == 40
    assert_frame_equal(a[["pid", "season", "a", "b"]], b[["pid", "season", "a", "b"]])
    assert not np.allclose(a.y, b.y)
    d3 = d.copy()
    m = d3.season == 2017
    d3.loc[m, "W"] = 1 - d3.loc[m, "W"]  # power: the season before does move the predictor
    assert not np.allclose(a.b, dismissal.forecast_panel(d3, seasons=[2018]).b)


# ============================================================== features: hand-built frames with hand-worked answers


def _hist(rows):
    """rows: dicts with defaults for the columns features.history reads."""
    base = dict(league="ipl", season=2020, batter_pid="x", bowler_pid="y", runs_bat=0, R=0, is_boundary=0, W=0, faced=1)
    return pd.DataFrame([{**base, **r} for r in rows])


def _bat(pid, runs, bnd, w, faced=1, **kw):
    return [
        dict(batter_pid=pid, runs_bat=r, R=r, is_boundary=b, W=k, faced=faced, **kw) for r, b, k in zip(runs, bnd, w)
    ]


def test_history_hand_values_batting():
    """Unshrunk, uncentred: P1 faces 0,0,1,4 (the 4 is a boundary, one dismissal) and is also bowled a wide; P2 hits two sixes."""
    h = _hist(
        _bat("P1", [0, 0, 1, 4], [0, 0, 0, 1], [1, 0, 0, 0])
        + _bat("P1", [0], [0], [0], faced=0)
        + _bat("P2", [6, 6], [1, 1], [0, 0])
    )
    out, n = features.history(h, "bat", shrunk=False, centre=False)
    assert n.to_dict() == {"P1": 4, "P2": 2}  # the wide is not a ball faced
    assert out.loc["P1"].to_dict() == pytest.approx(dict(runs=1.25, bnd=0.25, dot=-0.5, wk=-0.25))
    assert out.loc["P2"].to_dict() == pytest.approx(dict(runs=6.0, bnd=1.0, dot=0.0, wk=0.0))


def test_history_hand_values_bowling():
    """A bowler is credited with fewer runs, boundaries conceded; more dots and wickets. B1: runs charged 0,0,0,4 and a wide (1)."""

    def bowl(pid, R, bnd, w):
        return [
            dict(bowler_pid=pid, R=r, runs_bat=min(r, 4), is_boundary=b, W=k, faced=int(i < 4))
            for i, (r, b, k) in enumerate(zip(R, bnd, w))
        ]

    h = _hist(bowl("B1", [0, 0, 0, 4, 1], [0, 0, 0, 1, 0], [1, 0, 0, 0, 0]) + bowl("B2", [2, 2], [0, 0], [0, 0]))
    out, n = features.history(h, "bowl", shrunk=False, centre=False)
    assert n.to_dict() == {"B1": 5, "B2": 2}
    assert out.loc["B1"].to_dict() == pytest.approx(dict(runs=-1.0, bnd=-0.2, dot=0.6, wk=0.2))
    assert out.loc["B2"].to_dict() == pytest.approx(dict(runs=-2.0, bnd=0.0, dot=0.0, wk=0.0))


def test_history_centres_within_league_and_season():
    """Two leagues score at different levels in the same season: era and league level earn no credit."""
    rows = (
        _bat("P1", [4, 4], [0, 0], [0, 0], league="ipl")
        + _bat("P2", [0, 0], [0, 0], [0, 0], league="ipl")
        + _bat("P3", [10, 10], [0, 0], [0, 0], league="bbl")
        + _bat("P4", [6, 6], [0, 0], [0, 0], league="bbl")
    )
    out, _ = features.history(_hist(rows), "bat", shrunk=False, centre=True)
    assert out.runs.to_dict() == pytest.approx(dict(P1=2.0, P2=-2.0, P3=2.0, P4=-2.0))
    raw, _ = features.history(_hist(rows), "bat", shrunk=False, centre=False)
    assert raw.runs.to_dict() == pytest.approx(dict(P1=4.0, P2=0.0, P3=10.0, P4=6.0))
    later = _hist(
        rows
        + _bat("P1", [20, 20], [0, 0], [0, 0], league="ipl", season=2021)
        + _bat("P2", [20, 20], [0, 0], [0, 0], league="ipl", season=2021)
    )
    out2, _ = features.history(later, "bat", shrunk=False, centre=True)
    assert out2.runs["P1"] == pytest.approx(
        (2 + 2 + 0 + 0) / 4
    )  # season 2021 is centred on its own mean (20): contributes 0


def test_history_shrinkage_flag():
    """shrunk=True pulls every rate toward the weighted grand mean; shrunk=False is the plain mean per ball."""
    rng = np.random.default_rng(0)
    rows = []
    for i, nb in enumerate([3, 5, 8, 20, 40, 80, 150, 300]):
        rows += _bat(
            f"P{i}", rng.integers(0, 7, nb), rng.integers(0, 2, nb), rng.integers(0, 2, nb) * (rng.random(nb) < 0.1)
        )
    h = _hist(rows)
    raw, n = features.history(h, "bat", shrunk=False, centre=False)
    shr, _ = features.history(h, "bat", shrunk=True, centre=False)
    assert raw.runs.to_dict() == pytest.approx(h.groupby("batter_pid").runs_bat.mean().to_dict())
    mu = np.average(raw.runs, weights=n)
    assert (np.abs(shr.runs - mu) < np.abs(raw.runs - mu)).all()
    small, big = "P0", "P7"  # a small sample is pulled proportionally harder
    assert abs(shr.runs[small] - mu) / abs(raw.runs[small] - mu) < abs(shr.runs[big] - mu) / abs(raw.runs[big] - mu)


def test_demeaned_centres_each_league_season_phase_and_weights_deliveries():
    d = pd.DataFrame(
        dict(
            league=["ipl"] * 4 + ["bbl"] * 4,
            season=2019,
            phase=[0, 0, 1, 1] * 2,
            xr=[1.0, 3.0, 10.0, 12.0, 5.0, 5.0, 0.0, 2.0],
        )
    )
    out = features.demeaned(d)
    assert out.xr.tolist() == pytest.approx([-1, 1, -1, 1, 0, 0, -1, 1])
    assert out.w.tolist() == [1.0] * 4 + [0.5] * 4
    assert d.xr.tolist() == [1.0, 3.0, 10.0, 12.0, 5.0, 5.0, 0.0, 2.0]  # the input is not touched


def _gframe(rows):
    base = dict(
        league="ipl",
        season=2020,
        phase=0,
        xr=0.0,
        w=1.0,
        faced=1,
        runs_bat=0,
        R=0,
        W=0,
        is_boundary=0,
        bat_pos=5,
        innings=1,
        match_id=0,
        date=pd.Timestamp("2020-04-01"),
        batter_pid="x",
        bowler_pid="x",
    )
    return pd.DataFrame([{**base, **r} for r in rows])


CYC = [0, 1, 2, 0, 1, 2, 0, 1, 2, 0]


def _player_rows(pid, season, phases, xr, n_match=1, **kw):
    return [
        dict(
            batter_pid=pid,
            bowler_pid=pid,
            season=season,
            phase=p,
            xr=x,
            match_id=f"{pid}{season}{i % n_match}",
            date=pd.Timestamp(f"{season}-04-01") + pd.Timedelta(days=i % n_match),
            **kw,
        )
        for i, (p, x) in enumerate(zip(phases, xr))
    ]


@pytest.mark.parametrize("side", ["bat", "bowl"])
def test_granular_recent_window_is_three_seasons(side):
    """k-2..k: 10 balls a season for four seasons leave 30 recent balls (ft11 -> 40, ft12 -> 20)."""
    rng = np.random.default_rng(1)
    rows = []
    for s in (2017, 2018, 2019, 2020):
        rows += _player_rows("A", s, [0] * 4 + [1] * 2 + [2] * 4, rng.normal(size=10)) + _player_rows(
            "Z", s, [0] * 10, rng.normal(size=10)
        )
    G = features.granular(_gframe(rows), 2020, side)
    assert G.log_recent_weighted["A"] == pytest.approx(np.log1p(30))
    assert G.log_recent_weighted["Z"] == pytest.approx(np.log1p(30))


@pytest.mark.parametrize("side", ["bat", "bowl"])
def test_granular_phase_shares_sum_to_one(side):
    """Each phase's share is of the player's own recent balls: 12 + 6 + 12 of 30. Other leagues' balls count half."""
    rng = np.random.default_rng(2)
    rows = []
    for s in (2018, 2019, 2020):
        rows += _player_rows("A", s, [0] * 4 + [1] * 2 + [2] * 4, rng.normal(size=10)) + _player_rows(
            "Z", s, [1] * 10, rng.normal(size=10)
        )
    G = features.granular(_gframe(rows), 2020, side)
    assert G.loc["A", ["ph0_share", "ph1_share", "ph2_share"]].tolist() == pytest.approx([0.4, 0.2, 0.4])
    assert G.loc["Z", ["ph0_share", "ph1_share", "ph2_share"]].fillna(0).tolist() == pytest.approx([0, 1, 0])
    half = _gframe(rows).assign(
        league=lambda f: np.where(f.batter_pid == "A", "bbl", "ipl"),
        w=lambda f: np.where(f.batter_pid == "A", 0.5, 1.0),
    )
    H = features.granular(half, 2020, side)
    assert H.loc["A", ["ph0_share", "ph1_share", "ph2_share"]].sum() == pytest.approx(1.0)
    assert H.log_recent_weighted["A"] == pytest.approx(np.log1p(15))


@pytest.mark.parametrize("side,sign", [("bat", 1), ("bowl", -1)])
def test_granular_form_season_is_the_cutoff_season(side, sign):
    """A scores above par in season k and below in k-1; B the reverse. form_season is the season k form (ft13 reads k-1)."""
    rows = []
    for pid, (now, before) in (("A", (1.0, -1.0)), ("B", (-1.0, 1.0))):
        rows += _player_rows(pid, 2020, CYC, [now] * 10) + _player_rows(pid, 2019, CYC, [before] * 10)
    G = features.granular(_gframe(rows), 2020, side)
    assert sign * G.form_season["A"] > 0 > sign * G.form_season["B"]
    assert sign * G.form_ipl_season["A"] > 0 > sign * G.form_ipl_season["B"]


@pytest.mark.parametrize("side,sign", [("bat", 1), ("bowl", -1)])
def test_granular_form_10_is_the_latest_ten_matches(side, sign):
    """Fifteen matches, one ball each. A: five poor ones then ten good; B the reverse. The last ten are all good for A."""
    rows = []
    for pid, early, late in (("A", -1.0, 1.0), ("B", 1.0, -1.0)):
        rows += _player_rows(pid, 2020, CYC * 2, [early] * 5 + [late] * 10, n_match=15)
    G = features.granular(_gframe(rows), 2020, side)
    assert sign * G.form_10_matches["A"] > 0.5 and sign * G.form_10_matches["B"] < -0.5


def test_granular_batting_position_features():
    rows = []
    for i, pos in enumerate([1, 2, 3, 4]):
        rows += [
            dict(batter_pid="A", bowler_pid="y", match_id=f"m{i}", bat_pos=pos, phase=ph, xr=0.1 * i)
            for ph in (0, 1, 2)
        ]
    rows += [
        dict(batter_pid="A", bowler_pid="y", match_id="old", bat_pos=10, season=2016, phase=ph, xr=0.0)
        for ph in (0, 1, 2)
    ]  # outside the window
    rows += [dict(batter_pid="B", bowler_pid="y", match_id="b", bat_pos=8, phase=ph, xr=-0.1) for ph in (0, 1, 2)]
    G = features.granular(_gframe(rows), 2020, "bat")
    assert G.pos_mean["A"] == pytest.approx(2.5) and G.pos_top["A"] == pytest.approx(0.75)  # 1, 2, 3 are the top three
    assert G.pos_mean["B"] == 8 and G.pos_top["B"] == 0.0


def _planted(side, n=60, seed=3, seasons=(2018, 2019, 2020)):
    """Half the players are good at `side`, half poor. Good batters score more, hit more boundaries, play fewer dots, get out less;
    good bowlers the reverse of that (xr is runs conceded above par)."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        q = 1 if i % 2 == 0 else -1
        qq = q if side == "bat" else -q
        for s in seasons:
            for j in range(40):
                r = rng.random()
                bnd = int(rng.random() < 0.15 + 0.08 * qq)
                runs = 0 if rng.random() < 0.4 - 0.15 * qq else int(rng.integers(1, 7))
                rows.append(
                    dict(
                        batter_pid=f"P{i}",
                        bowler_pid=f"P{i}",
                        season=s,
                        phase=j % 3,
                        xr=0.5 * qq + rng.normal(0, 1),
                        is_boundary=bnd,
                        runs_bat=runs,
                        R=runs,
                        W=int(rng.random() < 0.06 - 0.03 * qq),
                        match_id=f"{i}-{s}-{j // 4}",
                        date=pd.Timestamp(f"{s}-04-01") + pd.Timedelta(days=j // 4),
                        bat_pos=int(rng.integers(1, 11)),
                    )
                )
    return _gframe(rows), np.array([1 if i % 2 == 0 else -1 for i in range(n)])


@pytest.mark.parametrize("side", ["bat", "bowl"])
def test_granular_good_players_score_positive_for_both_sides(side):
    """Planted truth: every granular rate is signed so that + is good for the player, batter or bowler."""
    d, q = _planted(side)
    G = features.granular(d, 2020, side).reindex([f"P{i}" for i in range(len(q))])
    for c in [
        "ph0_xr",
        "ph1_xr",
        "ph2_xr",
        "form_season",
        "form_ipl_season",
        "career",
        "form_10_matches",
        "bnd",
        "dot",
        "wk",
    ]:
        assert G[c][q > 0].mean() > G[c][q < 0].mean(), c
        assert np.corrcoef(G[c], q)[0, 1] > 0.3, c


def test_granular_noise_variance_is_delivery_weighted():
    """A (IPL, weight 1) outperforms; B (other league, weight .5) underperforms with larger residuals."""
    rows = _player_rows("A", 2020, CYC, [1.0] * 10) + _player_rows("B", 2020, CYC, [-3.0] * 10, league="bbl", w=0.5)
    d = _gframe(rows)
    s2 = (10 * 1.0 + 10 * 9.0 * 0.5) / (10 + 10 * 0.5)  # delivery-weighted mean square
    G = features.granular(d, 2020, "bat")
    total, n = pd.Series({"A": 10.0, "B": -15.0}), pd.Series({"A": 10.0, "B": 5.0})
    assert G.career.tolist() == pytest.approx(stats.shrink(total, n, s2).tolist())


def test_targets_by_hand():
    t = pd.DataFrame(
        dict(
            batter_pid=["A", "A", "A"],
            bowler_pid=["B", "B", "B"],
            faced=[1, 1, 0],
            xr=[1.0, 3.0, 100.0],
            x=[2.0, 5.0, 100.0],
        )
    )
    bat = features.targets(t, "bat")
    assert bat.loc["A"].to_dict() == pytest.approx(
        dict(n=2, y_runs=2.0, y_full=3.5, y_wk=1.5)
    )  # the wide is not a ball faced
    bowl = features.targets(t.iloc[:2], "bowl")
    assert bowl.loc["B"].to_dict() == pytest.approx(
        dict(n=2, y_runs=-2.0, y_full=-3.5, y_wk=-1.5)
    )  # fewer dismissals than expected = positive wk part


# ============================================================== forecast: prepare, models, search


def test_prepare_centres_targets_not_predictors():
    """Targets are centred within side x season; the as-of predictors keep their values (fc01: no centring; fc02: predictors centred)."""
    rng = np.random.default_rng(0)
    D = pd.DataFrame(dict(side=np.repeat(["bat", "bowl"], 60), season=np.tile(np.repeat([2018, 2019, 2020], 20), 2)))
    for c in forecast.TARGETS + forecast.RATE + ["effect_pooled"]:
        D[c] = rng.normal(0.3, 1, len(D)) + 0.5 * (D.season - 2018)
    out = forecast.prepare(D)
    assert np.allclose(out.groupby(["side", "season"])[forecast.TARGETS].mean(), 0, atol=1e-12)
    for c in forecast.RATE + ["effect_pooled"]:
        pd.testing.assert_series_equal(out[c], D[c])
    assert out.runs_all.mean() > 0.3  # predictors keep their level


def test_ols_has_an_intercept():
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(200, 2)), columns=["a", "b"])
    y = 3.0 + 2.0 * X.a - 1.0 * X.b
    train, test = X.iloc[:150].assign(y=y.iloc[:150]), X.iloc[150:].assign(y=y.iloc[150:])
    pred = forecast.fit_predict("ols", None, train, test, ["a", "b"], "y")
    np.testing.assert_allclose(pred, test.y.values, atol=1e-9)


def test_search_picks_a_well_penalised_ridge_on_a_strong_signal():
    """The target is the difference of two near-collinear predictors: only a weak penalty can recover it, a heavy one cannot.
    The nested search must choose a weak penalty in every scored season (fc05 picks the worst)."""
    rng = np.random.default_rng(2)
    rows = []
    for s in range(2012, 2020):
        f0 = rng.normal(size=200)
        f1 = f0 + rng.normal(0, 0.2, 200)
        rows.append(pd.DataFrame(dict(side="bat", season=s, f0=f0, f1=f1, y_runs=f0 - f1 + rng.normal(0, 0.02, 200))))
    D = pd.concat(rows, ignore_index=True)
    out, chosen = forecast.chained(D, "ridge", ["f0", "f1"])
    alphas = [eval(v)["alpha"] for v in chosen.setting]
    assert len(alphas) == 3 and max(alphas) <= 3
    ev = D.season >= 2017
    assert np.corrcoef(out[ev], D.y_runs[ev])[0, 1] > 0.95


# ============================================================== forecast.build on the synthetic world (one build, shared)

S_BUILD, K_BUILD = 2012, 2011


@pytest.fixture(scope="module")
def built(root):
    """forecast.build([2016]) once, with the history and granular frames it computed recorded for the checks below."""
    import os

    mp, cwd, rec = pytest.MonkeyPatch(), os.getcwd(), dict(hist=[], gran=[])
    os.chdir(root)
    mp.setattr(context, "USE_CACHE", False)
    asof.table.cache_clear()
    real_h, real_g = features.history, features.granular

    def history(h, side, shrunk=True, centre=True):
        out = real_h(h, side, shrunk, centre)
        rec["hist"].append((side, h, out))
        return out

    def granular(d, k, side):
        out = real_g(d, k, side)
        rec["gran"].append((side, out))
        return out

    mp.setattr(features, "history", history)
    mp.setattr(features, "granular", granular)
    try:
        D, H, drift = forecast.build([S_BUILD])
    finally:
        mp.undo()
        os.chdir(cwd)
        asof.table.cache_clear()
    rec["asof"] = None
    yield dict(D=D, H=H, drift=drift, rec=rec, root=root)


def _raw(root, name):
    return pd.read_parquet(root / f"data/derived/{name}.parquet")


def test_dataset_target_is_the_target_season_only(built):
    """fc14, fc15: a player's target row counts their deliveries in season s alone, and only players with >= 60 of them are rows."""
    D, ipl = built["D"], _raw(built["root"], "ipl")
    ipl = ipl[(ipl.season == S_BUILD) & ipl.fit_ok]
    count = {"bat": ipl[ipl.faced == 1].batter_pid.value_counts(), "bowl": ipl.bowler_pid.value_counts()}
    for side in ("bat", "bowl"):
        g = D[D.side == side].set_index("pid")
        assert (count[side] < 60).any()  # there are players the floor must drop
        assert set(g.index) == set(count[side][count[side] >= 60].index)
        assert (g.n == count[side].reindex(g.index)).all()
    assert D.n.min() >= 60 and (D.season == S_BUILD).all()


def test_dataset_history_window_is_the_last_three_seasons(built):
    """fc12: log_recent counts a player's as-of deliveries in seasons k-2..k, no more and no fewer."""
    D = built["D"]
    a = AsOf(POOLED, K_BUILD).df
    a = a[a.season.between(K_BUILD - 2, K_BUILD)]
    count = {"bat": a[a.faced == 1].batter_pid.value_counts(), "bowl": a.bowler_pid.value_counts()}
    assert a.season.nunique() == 3
    for side in ("bat", "bowl"):
        g = D[D.side == side]
        np.testing.assert_allclose(g.log_recent.values, np.log1p(count[side].reindex(g.pid).fillna(0).values))
    older = AsOf(POOLED, K_BUILD).df
    older = older[older.season == K_BUILD - 3].batter_pid.value_counts()
    thin = D[(D.side == "bat") & D.pid.isin(older.index) & ~D.pid.isin(count["bat"].index)]
    assert (thin.log_recent == 0).all()  # a player seen only before the window has no recent history


def test_dataset_groups_follow_prior_ipl_deliveries(built):
    """fc17: established = at least 120 prior IPL deliveries (batting or bowling), newcomer = fewer."""
    D = built["D"]
    a = AsOf(POOLED, K_BUILD).df
    prior = pd.concat([a[a.league == "ipl"].batter_pid, a[a.league == "ipl"].bowler_pid]).value_counts()
    n = D.pid.map(prior).fillna(0)
    assert set(D.group) == {"established", "newcomer"}
    assert (D.group[n >= 120] == "established").all() and (D.group[n < 120] == "newcomer").all()


def _unseen(D):
    return D[(D.log_prior_ipl == 0) & (D.log_prior_other == 0)]


def test_dataset_newcomers_get_neutral_values(built):
    """fc08, fc18: a player with no history at all gets effect 0, drift mean 0 and the prior drift sd (never a maximum over players)."""
    D, drift = built["D"], built["drift"]
    new = _unseen(D)
    assert len(new) >= 3
    assert (new.effect_pooled == 0).all() and (new.effect_split == 0).all() and (new.ss_mean == 0).all()
    for side, g in new.groupby("side"):
        p = drift[(drift.side == side) & (drift.season == S_BUILD)].iloc[0]
        np.testing.assert_allclose(g.ss_sd.values, np.sqrt(p.tau**2 + p.q))
    other_only = D[(D.log_prior_ipl == 0) & (D.log_prior_other > 0)]
    assert (other_only.effect_split == 0).all()  # no IPL history: no IPL-only rating


def test_dataset_unseen_players_get_the_asof_mean_history(built):
    """fc09: a player absent from the history window gets the mean of the history rates over the players in it (not 0)."""
    D, rec = built["D"], built["rec"]
    for side, (_, h, (fa, na)) in zip(("bat", "bowl"), [r for r in rec["hist"] if r[1].league.nunique() > 1]):
        g = D[(D.side == side) & (D.log_recent == 0)]
        assert len(g) >= 1
        for c in fa:
            assert abs(fa[c].mean()) > 1e-7
            np.testing.assert_allclose(g[f"{c}_all"].values, fa[c].mean())


def test_forecast_fills_missing_granular_with_the_asof_population_mean(built):
    """fc10: a missing granular predictor is the mean over every as-of player, not over the players being forecast."""
    D, rec = built["D"], built["rec"]
    assert [s for s, _ in rec["gran"]] == ["bat", "bowl"]
    for side, G in rec["gran"]:
        g = D[D.side == side]
        expected = G.reindex(g.pid.values).fillna(G.mean())
        assert G.reindex(g.pid.values).isna().any().any()  # there is something to fill
        for c in G.columns:
            np.testing.assert_allclose(g[c].values, expected[c].values, err_msg=c)


# ============================================================== asof and tune


@pytest.mark.parametrize("spec", [SPLIT, POOLED], ids=["split", "pooled"])
def test_asof_drops_matches_that_are_not_fit_ok(spec):
    """ao02: abandoned, tied-without-result or shortened matches are in the table but never in a fit window."""
    full = asof.deliveries(spec.multi_league)
    k = 2014
    inside = full[full.season <= k]
    assert (~inside.fit_ok).any() and inside.fit_ok.any()
    a = AsOf(spec, k)
    assert a.df.fit_ok.all()
    assert len(a.df) == int((inside.fit_ok).sum())
    assert set(a.df.match_id) == set(inside[inside.fit_ok].match_id)


def test_tuning_prediction_credits_the_bowler_with_the_right_sign():
    """tn03: the prediction is phase mean + batter effect - bowler effect. A target that falls with a planted bowler skill
    (runs against good bowlers are lower) must be predicted to fall with the same skill, in every tuning fold."""
    d = tune.burn_in(JOINT)
    skill = synthetic.World(0).bowl
    d["z"] = -3.0 * skill[d.bowler_pid.map(lambda p: int(p, 16)).values]
    pred = tune.predictions(d, "z", 800, 400, 3.0)
    for s in tune.FOLDS:
        test = d[d.season == s]
        assert np.corrcoef(pred[s], test.z.values)[0, 1] > 0.3, s
