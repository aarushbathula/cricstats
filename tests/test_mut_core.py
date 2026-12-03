"""Mutation-killing tests for the core modules (ingest, runvalue, context, effects, stats, state_space, reliability).

Each test is built on a synthetic or hand-computed truth; none needs real data. Mutant id -> test:

ing06 test_nine_wickets_is_not_all_out          ing36 test_ball_in_over_counts_legal_balls_before
ing08 test_chase_without_target_overs_is_full   ing37 test_phase_boundaries
ing13 test_stated_target_is_used                ing38 test_phase_boundaries
ing14 test_penalty_runs_count_in_total          ing39 test_batting_position_order_of_appearance
ing33 test_rrr_is_capped_at_36                  ing42 test_bat_won_follows_the_winner
ing34 test_crr_uses_six_balls_an_over           ing43 test_rem_runs_includes_the_current_ball
ing35 test_crr_is_nan_before_the_first_ball     ing45 test_two_wickets_one_ball_first_is_recorded
ing46 test_kotla_venue_alias                    ing47 test_renamed_team_still_wins
ing50 test_missing_cutoff_guard                 ing51 test_other_league_venues_are_prefixed
ing52 test_season_label_is_first_year
rv02 test_wicket_value_is_clamped_at_zero       rv15 test_dispersion_ignores_near_zero_states
rv05 test_wicket_value_is_after_the_ball        rv17 test_cell_weights_pin_the_fit
rv06 test_nine_down_wicket_costs_all_resource   rv19/rv20/rv21 test_winprob_*
rv09 test_resource_curve_hand_value             rv22 test_league_multiplier_scales_resource
cx02 test_frame_xr_is_runs_minus_expected       cx03/cx05 test_wicket_model_predicts_wicket_rate
cx04 test_runs_model_targets_charged_runs       cx06 test_cache_key_changes_with_runvalue_source
cx07 (equivalent: the row hash already covers the length)
cx09 test_cache_key_covers_remaining_runs_columns
cx10 test_tree_count_is_honoured                cx11 test_min_leaf_prevents_small_splits
cx12 test_cache_is_not_read_when_off
ef02/ef16/ef23 test_bowling_roles               ef04/ef14/ef15 test_batting_roles_and_unfaced_rows
ef05/ef06/ef08 test_penalty_assignment          ef09/ef10/ef17 test_recency_weights
ef11 test_league_weights                        ef13 test_centring_is_delivery_weighted
ef18 test_nan_residuals_are_dropped             ef19/ef20/ef22 test_split_*
ef21 test_joint_uses_the_full_residual          ef24/ef25 test_season_phase_league_terms_absorb_levels
st03 test_shrink_hand_value                     st10 test_interval_is_95
st14 test_holm_rejects_at_alpha                 st16/st17 test_p_value_hand_values
st18 test_two_way_skips_empty_draws
ss02 test_state_space_picks_the_best_likelihood ss06/ss12 test_bowler_sign
ss07 test_predictive_sd_includes_drift          ss08 test_noise_variance_is_weighted_second_moment
ss09 test_zero_drift_is_available               ss11 equivalent (constant shifts every grid point equally)
ss13 test_panel_weights
rl03 test_ceiling_demeans_within_season         rl04 test_halves_split_alternate_matches
"""

import types

import numpy as np
import pandas as pd
import pytest

from fixtures import NAMES, build, d, full_innings, inn, match
from t20skill import context, effects, ingest, reliability, runvalue as RV, state_space, stats
from t20skill.config import JOINT, PENALTIES, POOLED, SPLIT

pytestmark = pytest.mark.usefixtures("repo")  # no synthetic world needed: everything here is built in place

P = NAMES


def rows(*innings, **kw):
    b, m = build(match(list(innings), **kw))
    return b.reset_index(drop=True), m


def short(team="Team B", n=3):
    return inn(team, [d(bat="B1", bowl="A1", non="B2", r=1) for _ in range(n)])


# ======================================================================= ingest


def test_nine_wickets_is_not_all_out():
    kill = lambda n: [d(wk=[("bowled", "A1")]) for _ in range(n)] + [d() for _ in range(20)]
    b, m = build(
        match([inn("Team A", kill(9)), short()], mid="m9"), match([inn("Team A", kill(10)), short()], mid="m10")
    )
    ok = m.set_index("match_id").fit_ok
    assert not ok["m9"] and ok["m10"]  # ten down ends an innings; nine down does not


def test_chase_without_target_overs_is_full_length():
    first = full_innings("Team A", ["A1", "A2"])
    _, m = rows(first, short())  # no stated target at all: a normal full-length chase
    assert m.fit_ok.iloc[0]
    _, m = rows(
        full_innings("Team A", ["A1", "A2"]), inn("Team B", [d(bat="B1", non="B2")], target=dict(runs=50, overs=10))
    )
    assert not m.fit_ok.iloc[0]  # a 10-over target is a shortened match


def test_stated_target_is_used():
    b, _ = rows(
        full_innings("Team A", ["A1", "A2"]),
        inn("Team B", [d(bat="B1", non="B2", r=1) for _ in range(5)], target=dict(runs=150, overs=20)),
    )
    c = b[b.innings == 2]
    assert list(c.need) == [150, 149, 148, 147, 146]  # the derived target would be 121


def test_penalty_runs_count_in_total():
    ds = [d(r=1) for _ in range(10)]
    b, _ = rows(inn("Team A", ds, penalty_runs=dict(pre=3, post=5)), short())
    x = b[b.innings == 1]
    assert x.runs_before.iloc[0] == 3  # pre-innings penalty is already on the board
    assert x.rem_runs.iloc[0] == 15 and x.rem_runs.iloc[-1] == 18 - 12  # total 10 + 3 + 5 = 18
    assert list(b[b.innings == 2].need) == [19, 18, 17]


def test_rrr_is_capped_at_36():
    b, _ = rows(
        full_innings("Team A", ["A1", "A2"]),
        inn("Team B", [d(bat="B1", non="B2") for _ in range(2)], target=dict(runs=1000, overs=20)),
    )
    assert (b[b.innings == 2].rrr == 36).all()
    b, _ = rows(full_innings("Team A", ["A1", "A2"]), short())
    assert b[b.innings == 2].rrr.iloc[0] == pytest.approx(121 / 120 * 6)  # below the cap: untouched


def test_crr_uses_six_balls_an_over():
    b, _ = rows(full_innings("Team A", ["A1", "A2"], total_per_ball=2), short())
    x = b[b.innings == 1]
    assert (x.crr.iloc[1:] == 12.0).all()  # 2 runs a ball is 12 an over


def test_crr_is_nan_before_the_first_ball():
    b, _ = rows(full_innings("Team A", ["A1", "A2"]), short())
    assert b[b.innings == 1].crr.iloc[0] != b[b.innings == 1].crr.iloc[0]
    assert b[b.innings == 2].crr.iloc[0] != b[b.innings == 2].crr.iloc[0]


def test_ball_in_over_counts_legal_balls_before():
    wide = d(ex={"wides": 1})
    b, _ = rows(inn("Team A", [d(), wide, d(), d(), d(), d(), d(), d()]), short())
    x = b[b.innings == 1]
    assert list(x.over) == [0] * 7 + [1]
    assert list(x.ball_in_over) == [
        0,
        1,
        1,
        2,
        3,
        4,
        5,
        0,
    ]  # the first ball of an over is ball 0, a wide sits behind the legal balls so far


def test_phase_boundaries():
    b, _ = rows(full_innings("Team A", ["A1", "A2"]), short())
    ph = b[b.innings == 1].groupby("over").phase.first()
    assert [ph[o] for o in (0, 5, 6, 14, 15, 19)] == [0, 0, 1, 1, 2, 2]


def test_batting_position_order_of_appearance():
    ds = (
        [d(bat="A1", non="A2", wk=[("bowled", "A1")])]
        + [d(bat="A3", non="A2") for _ in range(10)]
        + [d(bat="A3", non="A2", wk=[("bowled", "A2")])]
        + [d(bat="A3", non="A4") for _ in range(20)]
    )
    b, _ = rows(inn("Team A", ds), short())
    pos = b[b.innings == 1].drop_duplicates("batter_pid").set_index("batter_pid").bat_pos
    assert pos[P["A1"]] == 1 and pos[P["A3"]] == 3  # the opening non-striker is second, not tied with the striker
    x = b[b.innings == 1]
    assert x.bat_pos.iloc[0] == 1


def test_bat_won_follows_the_winner():
    b, _ = rows(full_innings("Team A", ["A1", "A2"]), short(), outcome=dict(winner="Team A", by=dict(runs=1)))
    assert (b[b.innings == 1].bat_won == 1).all() and (b[b.innings == 2].bat_won == 0).all()
    b, _ = rows(full_innings("Team A", ["A1", "A2"]), short(), outcome=dict(winner="Team B", by=dict(wickets=1)))
    assert (b[b.innings == 1].bat_won == 0).all() and (b[b.innings == 2].bat_won == 1).all()


def test_rem_runs_includes_the_current_ball():
    b, _ = rows(full_innings("Team A", ["A1", "A2"]), short(n=10))
    x = b[b.innings == 1]
    assert list(x.rem_runs) == list(range(120, 0, -1))  # the ball about to be bowled is still to come
    y = b[b.innings == 2]
    assert list(y.rem_runs) == list(range(10, 0, -1))


def test_two_wickets_one_ball_first_is_recorded():
    b, _ = rows(inn("Team A", [d(wk=[("caught", "A1"), ("run out", "A2")]), d()]), short())
    r = b[b.innings == 1].iloc[0]
    assert r.out_pid == P["A1"] and r.out_kind == "caught"
    assert r.W == 1


def test_kotla_venue_alias():
    b, _ = build(
        match([full_innings("Team A", ["A1", "A2"]), short()], venue="Feroz Shah Kotla, Delhi", mid="m1"),
        match([full_innings("Team A", ["A1", "A2"]), short()], venue="Arun Jaitley Stadium", mid="m2"),
    )
    assert set(b.venue_c) == {"Kotla"}


def test_renamed_team_still_wins():
    mid, doc = match(
        [inn("Delhi Daredevils", [d(r=1) for _ in range(120)]), short("Royal Challengers Bangalore")],
        outcome=dict(winner="Delhi Capitals", by=dict(runs=1)),
    )
    b, _ = build((mid, doc))
    x = b[b.innings == 1]
    assert (x.bat_team == "Delhi Capitals").all() and (x.bat_won == 1).all()


def test_missing_cutoff_guard(monkeypatch):
    monkeypatch.setattr(ingest, "CUTOFF_DAY", {})
    mk = lambda y: pd.DataFrame({"season": [y], "date": [pd.Timestamp(f"{y}-04-01")]})
    for y in (2013, 2014, 2026):
        with pytest.raises(ValueError):
            ingest.cutoffs(mk(y))
    assert ingest.cutoffs(mk(2012))[2012] == pd.Timestamp(
        "2012-04-01"
    )  # before the auction era the first match is the cutoff


def test_other_league_venues_are_prefixed():
    ipl, m = build(
        match([full_innings("Team A", ["A1", "A2"]), short()], date="2014-04-01", season="2014", venue="Home")
    )
    other = match(
        [full_innings("Team A", ["A1", "A2"]), short()], date="2014-05-01", season="2014", venue="Away", mid="o1"
    )
    D, M = ingest.combine(ipl, m, [("bbl", [other])])
    assert set(D[D.league == "bbl"].venue_c) == {"bbl:Away"} and set(D[D.league == "ipl"].venue_c) == {"Home"}
    assert set(M[M.league == "bbl"].venue_c) == {"bbl:Away"}


def test_season_label_is_first_year():
    _, m = rows(full_innings("Team A", ["A1", "A2"]), short(), date="2020-12-01", season="2020/21")
    assert m.season.iloc[0] == 2020
    b, m = build(
        match([full_innings("Team A", ["A1", "A2"]), short()], date="2020-12-01", season="2020/21", mid="a"),
        match([full_innings("Team A", ["A1", "A2"]), short()], date="2021-01-10", season="2020/21", mid="b"),
    )
    assert set(b.season) == {2020}  # both matches belong to the season that started in 2020


# ======================================================================= runvalue

PAR = dict(z0=np.array([200.0] * 10), k0=np.array([1.5] * 10), m=np.array([1.0, 1.2] + [1.0] * 6), phi=4.0)


def test_resource_curve_hand_value():
    z = RV.resource(np.array([60, 120]), np.array([0, 0]), np.array([0, 0]), PAR)
    assert z[0] == pytest.approx(200 * (1 - np.exp(-60 * 1.5 / 200)))  # 200 * (1 - e^-0.45) = 72.4...
    assert z[0] == pytest.approx(72.4, abs=0.1) and z[1] > z[0] and z[1] < 200


def test_league_multiplier_scales_resource():
    z = RV.resource(np.array([60, 60]), np.array([2, 2]), np.array([0, 1]), PAR)
    assert z[1] == pytest.approx(1.2 * z[0])


def _frame(**kw):
    n = len(next(iter(kw.values())))
    base = dict(
        balls_left=np.full(n, 60),
        legal=np.ones(n, int),
        wkts_before=np.zeros(n, int),
        is_chase=np.zeros(n, int),
        need=np.full(n, np.nan),
    )
    base.update({k: np.asarray(v) for k, v in kw.items()})
    return pd.DataFrame(base)


def test_wicket_value_is_after_the_ball():
    V = RV.wicket_value(PAR, _frame(balls_left=[1, 10, 10], legal=[1, 1, 0]), False)
    z = lambda b, w: RV.resource(np.array([b]), np.array([w]), np.array([0]), PAR)[0]
    assert V[0] == 0.0  # last legal ball: nothing is left after it
    assert V[1] == pytest.approx(z(9, 0) - z(9, 1)) and V[2] == pytest.approx(z(10, 0) - z(10, 1))


def test_nine_down_wicket_costs_all_resource():
    z = lambda b, w: RV.resource(np.array([b]), np.array([w]), np.array([0]), PAR)[0]
    V = RV.wicket_value(PAR, _frame(wkts_before=[9, 12], balls_left=[40, 40]), False)
    assert V[0] == pytest.approx(z(39, 9)) and V[1] == pytest.approx(z(39, 9))  # the tenth wicket ends the innings


def test_wicket_value_is_clamped_at_zero():
    odd = dict(PAR, z0=np.array([100.0, 150.0] + [100.0] * 8))  # a (wrong) curve that gains from a wicket at 0 down
    V = RV.wicket_value(odd, _frame(balls_left=[60, 60, 60], wkts_before=[0, 1, 2]), False)
    assert (V >= 0).all() and V[0] == 0.0 and V[1] > 0


def test_cell_weights_pin_the_fit():
    """One heavy cell the curve must pass through, two single-row cells that disagree with any such curve."""

    def row(b, n, y):
        return pd.DataFrame(
            dict(is_chase=0, balls_left=b, wkts_before=0, rem_runs=float(y), league_code=0), index=range(n)
        )

    df = pd.concat([row(60, 2500, 150), row(20, 1, 140), row(100, 1, 100)], ignore_index=True)
    par = RV.fit_remaining(df, False)
    z = RV.resource(np.array([60]), np.array([0]), np.array([0]), par)[0]
    assert abs(z - 150) < 0.5


def test_dispersion_ignores_near_zero_states():
    rng = np.random.default_rng(3)
    z0, k0 = (
        np.array([270, 230, 190, 160, 120, 90, 60, 40, 25, 15.0]),
        np.array([2.2, 2.2, 2.1, 2.0, 2.0, 1.9, 1.8, 1.7, 1.5, 1.2]),
    )
    truth = dict(z0=z0, k0=k0, m=np.ones(8))
    b, w = rng.integers(1, 121, 20000), rng.integers(0, 10, 20000)
    z = RV.resource(b, w, np.zeros(len(b), int), truth)
    y = z + rng.normal(0, 1, len(b)) * np.sqrt(4.0 * z)
    low = np.where(z <= 5)[0]
    y[low] = 40.0 * (rng.random(len(low)) < z[low] / 40.0)  # same mean, but a wildly spiky spread at tiny z
    extra = pd.DataFrame(dict(is_chase=0, balls_left=rng.integers(1, 4, 8000), wkts_before=9, league_code=0))
    zl = RV.resource(extra.balls_left.values, extra.wkts_before.values, np.zeros(8000, int), truth)
    extra["rem_runs"] = 40.0 * (rng.random(8000) < zl / 40.0)
    df = pd.concat(
        [pd.DataFrame(dict(is_chase=0, balls_left=b, wkts_before=w, rem_runs=y, league_code=0)), extra],
        ignore_index=True,
    )
    par = RV.fit_remaining(df, False)
    assert par["phi"] == pytest.approx(4.0, abs=0.4)


def _wp_frame(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for chase in (0, 1):
        runs, need = rng.integers(0, 200, n), rng.integers(1, 200, n)
        bl, wk = rng.integers(1, 121, n), rng.integers(0, 10, n)
        z = (runs - 100) / 25 - 0.5 * wk if chase == 0 else -(need - 80) / 25 - 0.5 * wk
        won = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
        out.append(
            pd.DataFrame(
                dict(
                    is_chase=chase,
                    balls_left=bl,
                    wkts_before=wk,
                    runs_before=runs,
                    need=need if chase else np.nan,
                    bat_won=won,
                    league_code=0,
                )
            )
        )
    return pd.concat(out, ignore_index=True)


@pytest.fixture(scope="module")
def wp():
    return RV.fit_winprob(_wp_frame(), False)


def _probe(chase, **kw):
    n = 1
    base = dict(
        is_chase=chase, balls_left=60, wkts_before=2, runs_before=100, need=80.0 if chase else np.nan, league_code=0
    )
    base.update(kw)
    return pd.DataFrame(base, index=[0])


def test_winprob_innings_one_rises_with_runs_scored(wp):
    lo, hi = (RV.predict_winprob(wp, _probe(0, runs_before=r), False)[0] for r in (40, 170))
    assert hi - lo > 0.4  # also fails if the two innings' models or features are swapped


def test_winprob_chase_falls_with_runs_needed(wp):
    easy, hard = (RV.predict_winprob(wp, _probe(1, need=n), False)[0] for n in (20.0, 180.0))
    assert easy - hard > 0.4


def test_winprob_falls_with_wickets_lost(wp):
    a = RV.predict_winprob(
        wp, pd.concat([_probe(0, wkts_before=0), _probe(0, wkts_before=8)], ignore_index=True), False
    )
    c = RV.predict_winprob(
        wp, pd.concat([_probe(1, wkts_before=0), _probe(1, wkts_before=8)], ignore_index=True), False
    )
    assert a[0] - a[1] > 0.2 and c[0] - c[1] > 0.2  # planted: each wicket costs 0.5 logits


# ======================================================================= context


def ctx_df(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    over, bio = rng.integers(0, 20, n), rng.integers(0, 6, n)
    chase = rng.integers(0, 2, n)
    balls_left = 120 - over * 6 - bio
    wk = np.minimum(rng.integers(0, 4, n) + over // 8, 9)
    wide = rng.random(n) < 0.25
    runs_bat = rng.poisson(0.6 + over * 0.12) * (~wide)
    need = np.where(chase == 1, 100 - rng.integers(0, 60, n), np.nan)
    W = (rng.random(n) < 0.04 + 0.01 * (over >= 15)).astype(int)
    return pd.DataFrame(
        dict(
            is_chase=chase,
            over=over,
            ball_in_over=bio,
            balls_left=balls_left,
            wkts_before=wk,
            need=need,
            rrr=need / balls_left * 6,
            runs_bat=runs_bat,
            R=runs_bat + 4.0 * wide,
            W=W,
            legal=(~wide).astype(int),
            rem_runs=np.maximum(150 - (120 - balls_left) * 1.2 - wk * 10 + rng.normal(0, 8, n), 0),
            is_boundary=(rng.random(n) < 0.3).astype(int),
            season=2015,
            league_code=0,
            runs_before=rng.integers(0, 150, n),
            bat_won=rng.integers(0, 2, n).astype(float),
            fit_ok=True,
        )
    )


@pytest.fixture(scope="module")
def fitted():
    df = ctx_df()
    models = context.fit(SPLIT, df)
    return df, models, context.predict(SPLIT, models, df)


def test_runs_model_targets_charged_runs(fitted):
    df, _, r = fitted
    assert abs(r.er.mean() - df.R.mean()) < 0.1  # R averages 1.4 more than runs_bat in this world
    assert r.er[df.over >= 18].mean() > r.er[df.over <= 1].mean() + 0.5  # and the model finds the planted over effect


def test_wicket_model_predicts_wicket_rate(fitted):
    df, _, r = fitted
    assert abs(r.ew.mean() - df.W.mean()) < 0.01  # not P(no wicket) and not the boundary rate (0.3)
    assert r.ew.max() < 0.2


def test_frame_xr_is_runs_minus_expected(tmp_path):
    df = ctx_df()
    a = types.SimpleNamespace(spec=SPLIT, k=2015, df=df)
    f = context.frame(a, tmp_path)
    assert abs(f.xr.mean()) < 0.05  # residual of a fitted model, not the raw charged runs (mean about 2)
    assert np.allclose(f.x, f.xr - f.V * (f.W - f.ew), atol=1e-4)


def test_tree_count_is_honoured(fitted):
    _, m, _ = fitted
    assert m["runs"].n_iter_ == 150 and m["wicket"].n_iter_ == 150
    step = pd.DataFrame(dict(ctx_df(1000, 1)))
    step["R"] = np.where(step.over >= 10, 6.0, 0.0)
    er = context.predict(SPLIT, context.fit(SPLIT, step), step).er
    assert np.abs(er - step.R).max() < 0.1  # 15 trees at rate 0.08 would leave a 1.7-run error


def test_min_leaf_prevents_small_splits():
    df = ctx_df(700, 2)  # 700 rows cannot be cut into two leaves of 400
    df["R"] = df.over * 1.0
    er = context.predict(SPLIT, context.fit(SPLIT, df), df).er
    assert np.ptp(er) < 1e-5


def test_cache_key_covers_remaining_runs_columns():
    df = ctx_df(500)
    k0 = context.digest(SPLIT, df)
    for col in ("rem_runs", "legal", "season", "R", "W", "need", "balls_left", "wkts_before", "is_chase"):
        d2 = df.copy()
        d2[col] = d2[col] + 1.0
        assert context.digest(SPLIT, d2) != k0, col
    d3 = df.copy()
    d3["league_code"] = 1
    assert context.digest(POOLED, d3) != context.digest(POOLED, df)


def test_cache_key_changes_with_runvalue_source(tmp_path, monkeypatch):
    h1 = context.code_hash()
    fake = tmp_path / "runvalue_other.py"
    fake.write_text("# a different resource function\n")
    monkeypatch.setattr(RV, "__file__", str(fake))
    assert context.code_hash() != h1


def test_cache_is_not_read_when_off(tmp_path, monkeypatch):
    df = ctx_df(800)
    a = types.SimpleNamespace(spec=SPLIT, k=2015, df=df)
    monkeypatch.setattr(context, "USE_CACHE", True)
    first = context.residuals(a, tmp_path)  # writes the cache
    path = next(tmp_path.glob("*.parquet"))
    poisoned = first.assign(x=999.0)
    poisoned.to_parquet(path)
    assert (context.residuals(a, tmp_path).x == 999.0).all()  # switched on: the cached file is trusted
    monkeypatch.setattr(context, "USE_CACHE", False)
    assert (context.residuals(a, tmp_path).x != 999.0).all()  # switched off: always a fresh fit


# ======================================================================= effects


def eff_df(rows):
    """rows: dicts with batter, bowler, y and optional season, phase, venue, league, pos, faced. Returns (df, y)."""
    df = pd.DataFrame(rows)
    for c, v in dict(season=2020, phase=1, venue="V", pos=4, faced=1).items():
        df[c] = df[c].fillna(v) if c in df else v
    df["batter_pid"], df["bowler_pid"], df["venue_c"], df["bat_pos"] = df.batter, df.bowler, df.venue, df.pos
    df["match_id"], df["innings"] = np.arange(len(df)), 1
    return df, df.y.astype(float)


def spread(batters, per, bowlers=("q1", "q2", "q3", "q4"), **fn):
    """per rows for each batter, bowlers cycling; fn maps batter -> dict of extra fields (or callables of the row index)."""
    out = []
    for b in batters:
        for i in range(per):
            r = dict(batter=b, bowler=bowlers[i % len(bowlers)])
            for k, v in fn.get(b, {}).items():
                r[k] = v(i) if callable(v) else v
            out.append(r)
    return out


def fit(df, y, k=2020, bat=1e-3, bowl=1e9, **kw):
    return effects.fit_effects(df, y, k, bat, bowl, **kw)


def test_penalty_assignment():
    """Two batters per venue, venue effect +1 / -1, batters penalised at 50: the batter/venue split has a closed form."""
    rows_ = spread(["p1", "p2"], 100, venue="V1", **{b: dict(venue="V1", y=1.0) for b in ("p1", "p2")}) + spread(
        ["p3", "p4"], 100, **{b: dict(venue="V2", y=-1.0) for b in ("p3", "p4")}
    )
    df, y = eff_df(rows_)
    e = fit(df, y, bat=50.0).bat_eff
    m, lb, lv = 100, 50.0, 500.0  # the venue penalty is 500 by design (heavy shrinkage of venue effects)
    resid = 1 / (1 + m / lb + 2 * m / lv)  # b = m * resid / lb
    assert e["p1"] == pytest.approx(m * resid / lb, abs=0.01) and e["p3"] == pytest.approx(-m * resid / lb, abs=0.01)
    assert e["p2"] == pytest.approx(e["p1"], abs=1e-6)


def test_season_phase_league_terms_absorb_levels():
    """Each batter lives in one phase (or league); the level of that phase (league) must not be credited to the batter."""
    rows_ = (
        spread(["x"], 120, x=dict(phase=2, y=1.0))
        + spread(["y"], 120, y=dict(phase=0, y=-1.0))
        + spread(["z"], 120, z=dict(phase=1, y=0.0))
    )
    df, y = eff_df(rows_)
    assert fit(df, y, bat=50.0).bat_eff.abs().max() < 0.01
    rows_ = spread(["m"], 120, m=dict(league="bbl", y=1.0)) + spread(["n"], 120, n=dict(league="ipl", y=0.0))
    df, y = eff_df(rows_)
    assert fit(df, y, bat=50.0).bat_eff.abs().max() < 0.01


def _two_season(a_old=1.0, **extra):
    rows_ = []
    for b, sgn in (("a", 1.0), ("b", -1.0)):
        rows_ += spread([b], 50, **{b: dict(season=2020, y=sgn * a_old, **extra)})
        rows_ += spread([b], 50, **{b: dict(season=2021, y=-sgn * a_old, **extra)})
    return eff_df(rows_)


def test_recency_weights():
    df, y = _two_season()
    w_old = 0.5 ** (1 / 2)
    e = fit(df, y, k=2021, half_life=2.0).bat_eff
    assert e["a"] == pytest.approx((w_old - 1) / (w_old + 1), abs=0.005)  # recent season counts more: a was bad lately
    assert e["b"] == pytest.approx(-e["a"], abs=1e-6)
    assert fit(df, y, k=2021).bat_eff["a"] == pytest.approx(0.0, abs=0.005)


def test_league_weights():
    rows_ = []
    for b, sgn in (("a", 1.0), ("b", -1.0)):
        rows_ += spread([b], 50, **{b: dict(league="ipl", y=sgn)}) + spread([b], 50, **{b: dict(league="bbl", y=-sgn)})
    df, y = eff_df(rows_)
    e = fit(df, y).bat_eff
    assert e["a"] == pytest.approx((1 - 0.5) / (1 + 0.5), abs=0.005)  # other-league rows count half


def test_centring_is_delivery_weighted():
    rng = np.random.default_rng(5)
    rows_ = spread(["a", "b"], 60, a=dict(season=2020, y=1.0), b=dict(season=2021, y=-0.5)) + spread(
        ["c"], 180, c=dict(season=2020, y=0.4)
    )
    rows_ += spread(["a"], 20, a=dict(season=2021, y=0.0))
    df, y = eff_df(rows_)
    y = y + rng.normal(0, 0.2, len(y))
    out = fit(df, y, k=2021, bat=5.0, bowl=5.0, half_life=1.0)
    w = 0.5 ** ((2021 - df.season.values) / 1.0)
    assert np.average(out.bat_eff.reindex(df.batter_pid).values, weights=w) == pytest.approx(0.0, abs=1e-9)
    assert np.average(out.bowl_eff.reindex(df.bowler_pid).values, weights=w) == pytest.approx(0.0, abs=1e-9)


def test_nan_residuals_are_dropped():
    df, y = _two_season()
    y2 = y.copy()
    y2.iloc[[0, 7, 150]] = np.nan
    got = fit(df, y2, k=2021, half_life=2.0)
    ref = fit(df.drop(index=[0, 7, 150]), y.drop(index=[0, 7, 150]), k=2021, half_life=2.0)
    assert np.isfinite(got.bat_eff[["a", "b"]]).all()
    assert np.allclose(got.bat_eff[["a", "b"]], ref.bat_eff[["a", "b"]]) and got.bat_n.sum() == len(df) - 3


def test_batting_roles_and_unfaced_rows():
    """Openers +1, middle order 0, tail -1; the role terms carry it because the players are frozen. Unfaced wides carry junk."""
    pos = dict(o1=1, o2=2, m1=4, m2=5, l1=8, l2=9)
    lvl = dict(o=1.0, m=0.0, l=-1.0)
    rows_ = []
    for b, p in pos.items():
        rows_ += spread([b], 60, **{b: dict(pos=p, phase=lambda i: i % 3, y=lvl[b[0]])})
        rows_ += spread([b], 20, **{b: dict(pos=p, faced=0, y=5.0 if b[0] == "o" else 0.0)})
    df, y = eff_df(rows_)
    e = fit(df, y, bat=1e9).bat_eff
    assert e["o1"] - e["m1"] == pytest.approx(1.0, abs=0.01) and e["m1"] - e["l1"] == pytest.approx(1.0, abs=0.01)
    assert e["o1"] == pytest.approx(e["o2"], abs=1e-6)
    flat = fit(df, y, bat=1e9, role_effect=False).bat_eff
    assert flat.abs().max() < 1e-3  # no role term: nothing for the frozen players to carry


def test_bowling_roles():
    """Death bowlers (half their balls at the death), powerplay bowlers, and middle-overs bowlers differ by group."""
    ph = dict(d1=[2, 1], d2=[2, 1], p1=[0, 1], p2=[0, 1], m1=[1], m2=[1])
    lvl = dict(d=-0.5, p=0.5, m=0.0)  # runs conceded relative to expectation: death bowlers are the good ones
    rows_ = []
    for bw, phases in ph.items():
        for i in range(120):
            rows_.append(
                dict(batter=("a1", "a2", "a3", "a4")[i % 4], bowler=bw, phase=phases[i % len(phases)], y=lvl[bw[0]])
            )
    df, y = eff_df(rows_)
    e = fit(df, y, bat=1e9, bowl=1e9).bowl_eff
    assert e["d1"] - e["p1"] == pytest.approx(1.0, abs=0.01) and e["d1"] - e["m1"] == pytest.approx(0.5, abs=0.01)
    assert e["d1"] > 0 > e["p1"]  # positive is good for the bowler


def _skill_world(seed=0, n=1600):
    rng = np.random.default_rng(seed)
    bats, bowls = [f"b{i}" for i in range(8)], [f"w{i}" for i in range(8)]
    sr, sw = rng.normal(0, 1, 8), rng.normal(0, 1, 8)
    br, bw = rng.normal(0, 1, 8), rng.normal(0, 1, 8)
    bi, wi = rng.integers(0, 8, n), rng.integers(0, 8, n)
    df, _ = eff_df(
        [dict(batter=bats[i], bowler=bowls[j], phase=int(rng.integers(0, 3)), pos=4, y=0.0) for i, j in zip(bi, wi)]
    )
    runs, wick = sr[bi] - br[wi], sw[bi] - bw[wi]
    return df, runs, wick, sr, sw, bats


def test_split_wicket_and_runs_parts_are_summed():
    df, runs, wick, sr, sw, bats = _skill_world()
    d_ = df.assign(xr=0.0, x=wick)  # wickets only
    e = effects.player_effects(SPLIT, d_, 2020)
    p = PENALTIES["split"]
    ref = effects.fit_effects(d_, d_.x, 2020, p["batter_wickets"], p["bowler_wickets"]).bat_eff
    assert (
        np.allclose(e.bat_eff.reindex(bats), ref.reindex(bats))
        and np.corrcoef(e.bat_eff.reindex(bats), sw)[0, 1] > 0.95
    )
    d_ = df.assign(xr=runs, x=runs)  # runs only: the wicket part is exactly zero, not a second copy of the runs
    e = effects.player_effects(SPLIT, d_, 2020)
    ref = effects.fit_effects(d_, d_.xr, 2020, p["batter_runs"], p["bowler_runs"])
    assert np.allclose(e.bat_eff.reindex(bats), ref.bat_eff.reindex(bats)) and np.allclose(
        e.bowl_eff.dropna(), ref.bowl_eff.dropna()
    )
    d_ = df.assign(xr=runs, x=runs + wick)  # both: the batter's total is the sum
    e = effects.player_effects(SPLIT, d_, 2020)
    assert np.corrcoef(e.bat_eff.reindex(bats), sr + sw)[0, 1] > 0.95


def test_joint_uses_the_full_residual():
    df, runs, wick, sr, sw, bats = _skill_world(1)
    e = effects.player_effects(JOINT, df.assign(xr=0.0, x=wick), 2020)  # x holds a signal that xr does not
    assert np.corrcoef(e.bat_eff.reindex(bats), sw)[0, 1] > 0.95 and e.bat_eff.std() > 0.01


# ======================================================================= stats


def test_shrink_hand_value():
    out = stats.shrink(np.array([10.0, 20.0, 30.0]), np.array([10, 10, 10]), 1.0)
    tau2 = 2 / 3 - 0.1  # between-player variance (2/3) less the sampling noise s2/n
    k = tau2 / (tau2 + 0.1)
    assert k == pytest.approx(0.85)
    assert list(out) == pytest.approx([2 - k, 2.0, 2 + k])


def test_interval_is_95():
    draws = pd.DataFrame({"s": np.arange(1001) / 1000.0})
    lo, hi = stats.interval(draws)
    assert lo["s"] == pytest.approx(0.025) and hi["s"] == pytest.approx(0.975)
    lo, hi = stats.interval(draws, 0.9)
    assert lo["s"] == pytest.approx(0.05) and hi["s"] == pytest.approx(0.95)


def test_holm_rejects_at_alpha():
    adj, rej = stats.holm([0.025], alpha=0.025)
    assert adj[0] == 0.025 and rej[0]  # an adjusted p equal to alpha is rejected
    adj, rej = stats.holm([0.04, 0.01, 0.03])
    assert (
        list(adj) == pytest.approx([0.06, 0.03, 0.06])
        and list(rej) == [False, True, False]
        or list(rej) == [False, True, False]
    )


def test_p_value_hand_values():
    draws = np.array([-1.0] * 3 + [1.0] * 7)
    assert stats.p_two_sided(draws) == pytest.approx(2 * 0.3 + 1 / 11)  # two tails, plus the finite-draws correction
    assert stats.p_two_sided(np.arange(1, 1001)) == pytest.approx(1 / 1001)  # never exactly zero
    assert stats.p_two_sided(np.array([-1.0, 1.0])) == 1.0  # capped at one


def test_two_way_skips_empty_draws():
    g = pd.DataFrame({"pid": ["a"] * 5 + ["b"] * 5, "season": [1] * 5 + [2] * 5, "v": 1.0})
    out = stats.bootstrap_two_way(g, lambda f: dict(n=len(f)), draws=200)
    assert (out.n > 0).all() and len(
        out
    ) < 200  # draws where players and seasons never meet are skipped, not scored on nothing


# ======================================================================= state_space


def ss_frame(y, rows=20, noise=0.0, seed=0, w=1.0):
    """y: players x seasons array of true mean residuals. Returns the long frame forecast() takes."""
    rng = np.random.default_rng(seed)
    recs = []
    for i in range(y.shape[0]):
        for t in range(y.shape[1]):
            for _ in range(rows):
                recs.append((f"p{i}", f"p{i}", 2010 + t, y[i, t] + noise * rng.normal(), w))
    return pd.DataFrame(recs, columns=["batter_pid", "bowler_pid", "season", "xr", "w"])


def _walk(q_sd, players=60, seasons=8, seed=1):
    rng = np.random.default_rng(seed)
    return rng.normal(0, 0.08, (players, 1)) + np.cumsum(rng.normal(0, q_sd, (players, seasons)), axis=1)


def test_state_space_picks_the_best_likelihood():
    d_ = ss_frame(_walk(0.09), noise=1.0)
    _, info = state_space.forecast(d_, "bat")
    y, n, _ = state_space.panel(d_, "batter_pid", 1.0)
    ll = {(t, q): state_space.kalman(y, n, info["s2"], t * t, q)[2] for t in state_space.TAU for q in state_space.Q}
    assert ll[(info["tau"], info["q"])] == max(ll.values())
    assert info["q"] >= 1e-3  # the planted skill drifts a lot


def test_zero_drift_is_available():
    d_ = ss_frame(np.repeat(np.random.default_rng(2).normal(0, 0.05, (40, 1)), 8, axis=1), noise=0.0)
    _, info = state_space.forecast(d_, "bat")
    assert info["q"] == 0.0  # skill that never moves needs no drift


def test_bowler_sign():
    y = np.full((6, 4), 0.5)
    d_ = ss_frame(y)
    bat, _ = state_space.forecast(d_, "bat")
    bowl, _ = state_space.forecast(d_, "bowl")
    assert (bat.ss_mean > 0).all() and (bowl.ss_mean < 0).all()  # conceding more than expected is bad for a bowler
    pv, _, _ = state_space.panel(d_, "bowler_pid", -1.0)
    assert (pv == -0.5).all()


def test_predictive_sd_includes_drift():
    d_ = ss_frame(_walk(0.09), noise=1.0)
    out, info = state_space.forecast(d_, "bat")
    y, n, _ = state_space.panel(d_, "batter_pid", 1.0)
    _, P, _ = state_space.kalman(y, n, info["s2"], info["tau"] ** 2, info["q"])
    assert info["q"] > 0
    assert np.allclose(out.ss_sd**2, P + info["q"])


def test_noise_variance_is_weighted_second_moment():
    d_ = pd.DataFrame(dict(batter_pid=["a", "a"], bowler_pid="z", season=[2010, 2010], xr=[1.0, 3.0], w=[3.0, 1.0]))
    assert state_space.forecast(d_, "bat")[1]["s2"] == pytest.approx(
        (3 * 1 + 1 * 9) / 4
    )  # 3.0, not a mean-centred variance (1.5)
    d_ = pd.DataFrame(dict(batter_pid=["a", "a"], bowler_pid="z", season=[2010, 2010], xr=[2.0, 2.0], w=[1.0, 1.0]))
    assert state_space.forecast(d_, "bat")[1]["s2"] == pytest.approx(4.0)


def test_panel_weights():
    d_ = pd.DataFrame(dict(batter_pid=["a", "a"], bowler_pid="z", season=[2020, 2020], xr=[1.0, 3.0], w=[1.0, 0.5]))
    y, n, idx = state_space.panel(d_, "batter_pid", 1.0)
    assert y[0, 0] == pytest.approx((1 + 1.5) / 1.5) and n[0, 0] == pytest.approx(
        1.5
    )  # weighted mean over weighted count


# ======================================================================= reliability


def test_halves_split_alternate_matches():
    t = pd.DataFrame(dict(match_id=["m1", "m2", "m3", "m4"], batter_pid="p", xr=[1.0, 10.0, 3.0, 20.0]))
    h = reliability.halves(t, "bat", ["p"])
    assert h.a[0] == 2.0 and h.b[0] == 15.0  # matches 1 and 3 against 2 and 4


def test_ceiling_demeans_within_season():
    a, b = np.array([1.0, 2.0, 3.0, 4.0]), np.array([3.0, 4.0, 1.0, 2.0])
    H = pd.concat(
        [
            pd.DataFrame(dict(pid=range(4), a=a, b=b, side="bat", season=2020)),
            pd.DataFrame(dict(pid=range(4, 8), a=a + 10, b=b + 10, side="bat", season=2021)),
        ],
        ignore_index=True,
    )
    c = reliability.ceiling(H)
    assert c.split_half[0] == pytest.approx(
        -0.6
    )  # inside each season the halves disagree; the level gap between seasons is not skill


def test_cache_key_depends_on_win_probability_inputs():
    """The wicket value uses runs_before, bat_won and fit_ok; changing them must change the cache key (found by the mutation round)."""
    df = ctx_df(500)
    k0 = context.digest(SPLIT, df)
    for col in ("runs_before", "bat_won"):
        d2 = df.copy()
        d2[col] = d2[col] + 1.0
        assert context.digest(SPLIT, d2) != k0, col
    d3 = df.copy()
    d3["fit_ok"] = False
    assert context.digest(SPLIT, d3) != k0
