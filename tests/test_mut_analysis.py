"""Mutation-killing tests for the analysis modules (repeatability, repeat_fair, persistence, stabilisation, marcel,
wicketfc, calibration, dependence, intent, dismissal, toss). Hand-built or planted-truth data only.

mutant -> test (see each test for the planted truth)
rp07 rp08                                                    -> test_rp_raw_net_charges_wickets_with_the_right_sign
rp06                                                         -> test_rp_default_wicket_cost_is_the_mean_wicket_value
rp09 rp10 rp17                                               -> test_rp_sign_conventions_make_higher_better
rp15                                                         -> test_rp_batting_average_with_no_dismissal_is_runs_not_infinity
rp02 rp03                                                    -> test_rp_season_role_centring_uses_the_role_and_unknown_adjustment_raises
rp11 rp12 rp13                                               -> test_rp_pairs_thresholds_and_odd_even_split
rf04 rf05 rf06 rf07                                          -> test_rf_decide_margin_interval_and_tost_p
rf09                                                         -> test_rf_centre_is_within_league_and_season
rf11 rf12                                                    -> test_rf_holm_is_applied_to_the_tost_p_values_and_threshold_is_five_percent
rf13                                                         -> test_rf_success_needs_both_of_the_first_two_tests_to_pass
rf14 rf15                                                    -> test_rf_build_pairs_pairs_adjacent_seasons_and_needs_both_minimums
rf21                                                         -> test_rf_wicket_cost_is_the_mean_not_the_median
rf17 rf18 rf19 rf20                                          -> test_rf_sample_stats_signs_and_wides
sb01 sb02                                                    -> test_sb_match_table_keeps_exact_minimum_and_signs_bowlers
sb03 sb04                                                    -> test_sb_split_half_applies_spearman_brown_and_centres_each_season
sb05                                                         -> test_sb_odd_even_splits_whole_matches_not_alternate_rows
sb06                                                         -> test_sb_random_split_puts_half_the_matches_in_each_half
sb11                                                         -> test_sb_jackknife_variance_is_the_variance_of_the_mean
sb12 sb14                                                    -> test_sb_ceiling_uses_sample_variance_and_season_centring
sb16                                                         -> test_sb_ceiling_interval_has_its_bounds_the_right_way_round
ps02                                                         -> test_ps_noise_floor_adds_b
ps07 ps08                                                    -> test_ps_drift_test_p_values_use_the_boundary_half_and_the_plus_one
ps14 ps19                                                    -> test_ps_panel_drops_small_samples_and_batter_wides
ps15 ps16                                                    -> test_ps_lag_covariance_needs_both_seasons_and_the_lag_contrast_uses_lags_4_and_5
ps17                                                         -> test_ps_forecast_level_variance_includes_the_drift_step
mc04 mc05 mc11                                               -> test_mc_history_sums_centre_signs_and_lags
mc15                                                         -> test_mc_forecast_weights_unlisted_lags_at_zero
mc08 mc09                                                    -> test_mc_attach_demeans_and_gives_a_player_without_history_the_ballast_mean
mc06                                                         -> test_mc_choose_n0_picks_the_best_ballast_from_the_two_previous_seasons
mc12 mc13                                                    -> test_mc_targets_need_60_balls_and_are_centred
wf02 wf03                                                    -> test_wf_permutation_p_has_the_plus_one_and_shuffles_within_side_and_season
wf07 wf10                                                    -> test_wf_primary_holm_and_complexity_rule_gain_margin
wf08                                                         -> test_wf_correlation_interval_is_95_percent
cb03 cb05 cb06 cb12 cb13                                     -> test_cb_predictive_scales_centres_and_fills_unseen_players
cb11                                                         -> test_cb_student_t_log_score_has_the_stated_standard_deviation
dp11 dp12 dp13 dp14 dp15 dp16 dp18 dp19                      -> test_dp_build_residuals_ordering_and_filters
dp17                                                         -> test_dp_dismissal_series_pairs_each_ball_with_the_previous_balls_dot
dp08                                                         -> test_dp_excess_is_positive_for_streaky_sequences_and_negative_for_alternating_ones
in04 in05 in06 in12                                          -> test_in_history_axes_ability_intent_ballast_lags_and_fill
in07 in09                                                    -> test_in_tradeoff_partials_out_past_intent_with_5_4_3_weights_and_reduction_is_positive
in10                                                         -> test_in_reliability_is_centred_within_league_and_season
ds03 ds04                                                    -> test_ds_cv_mixture_hand_values_truncation_and_recovery
ds07                                                         -> test_ds_kind_flags_only_classify_credited_wickets
ds08 ds09 ds24                                               -> test_ds_bowler_table_expected_counts_use_league_season_rates
ds13 ds15                                                    -> test_ds_forecast_panel_predictors_count_only_bowled_and_lbw_and_shrink_with_the_binomial_variance
ds17                                                         -> test_ds_permutation_null_pairs_controllable_counts_with_controllable_expectations
ds19 ds20                                                    -> test_ds_h2_difference_is_controllable_minus_all_and_uses_the_two_way_bootstrap
ds21 ds22                                                    -> test_ds_equal_cv_simulation_plants_the_stated_cv_and_needs_both_conditions_to_declare
ts05 ts06 ts08                                               -> test_ts_boundary_lrt_p_and_gain_hand_values
ts12 ts13                                                    -> test_ts_load_sample_codes_chase_field_and_toss_win
ts14                                                         -> test_ts_restrict_keeps_venues_with_exactly_the_minimum
ts19                                                         -> test_ts_negative_control_is_centred_on_one_half
ts11 ts20 ts22 ts25                                          -> test_ts_loso_probability_follows_the_venue_effect_and_analyse_gain_definitions
ts15 ts16 ts17 ts18 ts21                                     -> test_ts_verdict_holm_assignment_and_hypothesis_rules
mc11 (history sums lose the bowler sign: the audit's old source line no longer exists; mutated by hand on `data[c] = ...`) -> test_mc_history_sums_centre_signs_and_lags
Equivalent, not tested: sb18 (swapping odd/even halves is symmetric), cb14 (parameters are constant within a side x season), ts24 (bat_team is constant within innings 2)
"""
import numpy as np
import pandas as pd
import pytest

from t20skill import repeatability as RP
from t20skill import repeat_fair as RF
from t20skill import stabilisation as SB
from t20skill import persistence as PS
from t20skill import marcel as MC
from t20skill import wicketfc as WF
from t20skill import calibration as CB
from t20skill import dependence as DP
from t20skill import intent as IN
from t20skill import dismissal as DS
from t20skill import toss as TS
from t20skill.config import JOINT
from t20skill.stats import holm


# ---------------------------------------------------------------- helpers
def frame(rows, **defaults):
    base = dict(match_id="m1", innings=1, batter_pid="a", bowler_pid="x", runs_bat=0, R=0.0, W=0, faced=1, legal=1, is_boundary=0,
                phase=0, bat_pos=1, xr=0.0, x=0.0, V=2.0, out_pid=None, out_kind=None, season=2015, league="ipl")
    base.update(defaults)
    return pd.DataFrame([{**base, **r} for r in rows])


def hand_deliveries():
    """Batter a: 4 faced balls (runs 4,0,0,0), out on the 4th (bowled). Batter b: 2 balls of 1 run. One wide to a by bowler y.
    Bowler x: 6 deliveries, 6 runs, 1 wicket. Bowler y: the wide only (1 run)."""
    rows = [dict(runs_bat=4, R=4.0, is_boundary=1, xr=1.0, x=1.0), dict(), dict(), dict(W=1, out_pid="a", out_kind="bowled", x=-1.0),
            dict(batter_pid="b", runs_bat=1, R=1.0, bat_pos=6, xr=-1.0), dict(batter_pid="b", runs_bat=1, R=1.0, bat_pos=6, xr=-1.0),
            dict(bowler_pid="y", R=1.0, faced=0, legal=0)]
    return frame(rows)


@pytest.fixture
def stub_effects(monkeypatch):
    def fe(d, y, k, *a, **kw):
        ids = sorted(set(d.batter_pid) | set(d.bowler_pid))
        return pd.DataFrame({"bat_eff": 0.0, "bowl_eff": 0.0, "bat_n": 1, "bowl_n": 1}, index=ids)
    monkeypatch.setattr(RP, "fit_effects", fe)
    monkeypatch.setattr(RP, "fit_split", lambda d, y, w, k: fe(d, y, k))


# ---------------------------------------------------------------- repeatability.sample_stats
def test_rp_raw_net_charges_wickets_with_the_right_sign(stub_effects):                         # rp07 rp08
    S = RP.sample_stats(JOINT, hand_deliveries(), 2015, cost=4.0)
    # batter a: mean(R - 4W) over their 4 faced balls = (4 + 0 + 0 + (0 - 4)) / 4 = 0 ; batter b: mean R = 1
    assert S["bat"].raw_net["a"] == pytest.approx(0.0) and S["bat"].raw_net["b"] == pytest.approx(1.0)
    # bowler x: 6 balls, R=6, W=1: bnet = (6 - 4) / 6, raw_net is the bowler's view: negated
    assert S["bowl"].raw_net["x"] == pytest.approx(-(6 - 4.0) / 6)


def test_rp_default_wicket_cost_is_the_mean_wicket_value(stub_effects):                         # rp06
    d = hand_deliveries().assign(V=3.0)
    S = RP.sample_stats(JOINT, d, 2015)                                                         # cost = 3.0
    assert S["bat"].raw_net["a"] == pytest.approx((4 - 3) / 4)
    assert S["bowl"].raw_net["x"] == pytest.approx(-(6 - 3.0) / 6)


def test_rp_sign_conventions_make_higher_better(stub_effects):                                  # rp09 rp17
    S = RP.sample_stats(JOINT, hand_deliveries(), 2015, cost=4.0)
    assert S["bowl"].economy["x"] == pytest.approx(-6 / 6 * 6)                                  # 6 runs off 6 legal balls: -6 per over
    assert S["bat"].dot_rate["a"] == pytest.approx(-3 / 4) and S["bat"].dot_rate["b"] == pytest.approx(0.0)
    assert S["bat"].strike_rate["a"] == pytest.approx(100.0)
    assert S["bowl"].dot_rate["x"] == pytest.approx(3 / 6)                                      # bowler dot-rate keeps its natural sign


def test_rp_batting_average_with_no_dismissal_is_runs_not_infinity(stub_effects):               # rp15
    S = RP.sample_stats(JOINT, hand_deliveries(), 2015, cost=4.0)
    assert S["bat"].average["b"] == pytest.approx(2.0) and np.isfinite(S["bat"].average).all()
    assert S["bat"].average["a"] == pytest.approx(4.0)


# ---------------------------------------------------------------- repeatability.demean_pairs
def test_rp_season_role_centring_uses_the_role_and_unknown_adjustment_raises():                # rp02 rp03
    g = pd.DataFrame(dict(season=[1] * 4, role_A=["open", "open", "low", "low"], m_A=[10.0, 12.0, 100.0, 102.0], m_B=[10.0, 12.0, 100.0, 102.0]))
    h, v = RP.demean_pairs(g, ["m"], "season_role")
    assert list(h.m_A) == [-1.0, 1.0, -1.0, 1.0]
    h, _ = RP.demean_pairs(g, ["m"], "season")
    assert h.m_A.mean() == pytest.approx(0.0) and h.m_A.iloc[0] < -40
    with pytest.raises(ValueError):
        RP.demean_pairs(g, ["m"], "nonsense")


# ---------------------------------------------------------------- repeatability.pairs: sample thresholds and halves
def test_rp_pairs_thresholds_and_odd_even_split(monkeypatch):                                    # rp11 rp12 rp13
    seen = []
    calls = []

    def season(spec, k, s):
        return pd.DataFrame(dict(match_id=[f"{s}-{i}" for i in range(6)], date=pd.to_datetime([f"{s}-04-{i + 1:02d}" for i in range(6)]), season=s))

    def stats(spec, d, k, cost=None):
        calls.append((k, tuple(d.match_id)))
        full = len(d) == 6                                                  # a whole season (adjacent design) vs half a season
        n = {"both": 130 if full else 70, "one": 130 if full else 70}
        # player "both" has enough balls in both samples; "one" has enough only in the FIRST sample of each pair
        first = len(calls) % 2 == 1
        ns = [n["both"], n["one"] if first else 10, 100 if full else 50]        # "mid": 100 (adjacent) / 50 (half)
        make = lambda side: pd.DataFrame({**{c: 1.0 for c in RP.METRICS[side] + RP.RATING}, "n": ns, "role": "mid"}, index=["both", "one", "mid"])
        return {"bat": make("bat"), "bowl": make("bowl")}
    monkeypatch.setattr(RP, "season", season)
    monkeypatch.setattr(RP, "sample_stats", stats)
    P = RP.pairs(JOINT, seasons=range(2010, 2012))
    split = P[(P.design == "split_half") & (P.side == "bat") & (P.season == 2010)]
    adj = P[(P.design == "adjacent") & (P.side == "bat")]
    assert set(split.pid) == {"both"}                      # "one" fails the minimum in sample B (OR would admit them); "mid" has 50 < 60
    assert set(adj.pid) == {"both"}                        # "mid" has 100 < 120 in both adjacent samples (a 60-ball floor would admit them)
    # halves are odd/even matches by date order, not first/second half of the season
    assert calls[0][1] == ("2010-0", "2010-2", "2010-4") and calls[1][1] == ("2010-1", "2010-3", "2010-5")


# ---------------------------------------------------------------- repeat_fair.decide
def test_rf_decide_margin_interval_and_tost_p():                                                # rf04 rf05 rf06 rf07
    draws = np.linspace(-0.2, 0.2, 1001)                    # symmetric, spreads wider than +-0.15 but inside +-0.30
    r = RF.decide(0.0, draws)
    assert RF.MARGIN == 0.15 and r["label"] == "INCONCLUSIVE"
    assert r["lo"] == pytest.approx(-0.19) and r["hi"] == pytest.approx(0.19)             # the 2.5/97.5 percentiles, not 5/95
    # a tight distribution well inside the margin: nothing beyond +-margin, so p = exactly 1/(n+1), never below it
    tight = np.linspace(-0.05, 0.05, 200)
    t = RF.decide(0.0, tight)
    assert t["label"] == "EQUIVALENT" and t["p_tost"] == pytest.approx(1 / 201)
    # one tail 30% beyond the margin, the other 0%: the p-value is the LARGER tail (plus the 1/(n+1) correction)
    skew = np.concatenate([np.full(30, -0.5), np.full(70, 0.0)])
    assert RF.decide(0.0, skew)["p_tost"] == pytest.approx(0.30 + 1 / 101)
    # label rules
    assert RF.decide(0.5, np.linspace(0.3, 0.7, 100))["label"] == "BETTER"
    assert RF.decide(-0.5, np.linspace(-0.7, -0.3, 100))["label"] == "WORSE"


# ---------------------------------------------------------------- repeat_fair.centre
def test_rf_centre_is_within_league_and_season():                                               # rf09
    P = pd.DataFrame(dict(league=["a", "a", "b", "b"], season=[1, 1, 1, 1], m_A=[1.0, 3.0, 101.0, 103.0], m_B=[1.0, 3.0, 101.0, 103.0]))
    Q = RF.centre(P, ["m"])
    assert list(Q.m_A) == [-1.0, 1.0, -1.0, 1.0]


# ---------------------------------------------------------------- repeat_fair.primary_tests aggregation
def _stub_primary(monkeypatch, labels, ps):
    it = iter(zip(labels, ps))
    monkeypatch.setattr(RF, "centre", lambda Q, m, by=None: Q)
    monkeypatch.setattr(RF, "difference_draws", lambda Q, a, r, draws=0, spearman=False: (0.0, np.zeros(2)))

    def decide(point, d, margin=RF.MARGIN):
        label, p = next(it)
        return dict(diff=point, lo=0.0, hi=0.0, label=label, p_tost=p)
    monkeypatch.setattr(RF, "decide", decide)
    return pd.DataFrame(dict(side=["bat", "bowl"] * 2, pid=[1, 2, 3, 4], season=[1, 1, 1, 1]))


def test_rf_holm_is_applied_to_the_tost_p_values_and_threshold_is_five_percent(monkeypatch):    # rf11 rf12
    P = _stub_primary(monkeypatch, ["EQUIVALENT"] * 4, [0.01, 0.02, 0.10, 0.90])
    R = RF.primary_tests(P, draws=2)
    assert list(R.p_tost_holm) == pytest.approx(list(holm([0.01, 0.02, 0.10, 0.90])[0]))
    assert R.p_tost_holm[0] == pytest.approx(0.04) and R.p_tost_holm[1] == pytest.approx(0.06)
    assert list(R.equivalence_supported) == [True, False, False, False]                      # 0.06 and 0.2 are not below 0.05


def test_rf_success_needs_both_of_the_first_two_tests_to_pass(monkeypatch):                      # rf13
    P = _stub_primary(monkeypatch, ["EQUIVALENT", "WORSE", "EQUIVALENT", "EQUIVALENT"], [1e-4] * 4)
    assert RF.primary_tests(P, draws=2).attrs["success"] is False
    P = _stub_primary(monkeypatch, ["EQUIVALENT", "BETTER", "WORSE", "WORSE"], [1e-4, 0.9, 0.9, 0.9])
    assert RF.primary_tests(P, draws=2).attrs["success"] is True                              # BETTER needs no equivalence support
    P = _stub_primary(monkeypatch, ["EQUIVALENT", "EQUIVALENT", "BETTER", "BETTER"], [1e-4, 0.9, 0.9, 0.9])
    assert RF.primary_tests(P, draws=2).attrs["success"] is False                             # EQUIVALENT but not supported


# ---------------------------------------------------------------- repeat_fair.build_pairs / sample_stats
def test_rf_build_pairs_pairs_adjacent_seasons_and_needs_both_minimums(monkeypatch):          # rf14 rf15
    S = pd.DataFrame(dict(league="x", side="bat", pid=["p1", "p2", "p3", "p1", "p2", "p3"], season=[2013] * 3 + [2014] * 3,
                          n=[200, 200, 50, 200, 50, 200], v=[1.0, 2.0, 3.0, 10.0, 20.0, 30.0]))
    monkeypatch.setattr(RF.context, "frame", lambda a: None)
    monkeypatch.setattr(RF.asof, "AsOf", lambda spec, k: None)
    monkeypatch.setattr(RF, "sample_stats", lambda frame, cost: S)
    P = RF.build_pairs(1, cost=1.0, first=2013, last=2014)
    assert list(P.pid) == ["p1"]                               # p2 fails in B, p3 fails in A: both minimums are required
    assert P.v_A.iloc[0] == 1.0 and P.v_B.iloc[0] == 10.0 and P.season.iloc[0] == 2013 and P.lag.iloc[0] == 1


def test_rf_wicket_cost_is_the_mean_not_the_median(monkeypatch):                                  # rf21
    monkeypatch.setattr(RF.asof, "AsOf", lambda spec, k: None)
    monkeypatch.setattr(RF.context, "residuals", lambda a: pd.DataFrame(dict(V=[0.0, 0.0, 9.0])))
    assert RF.wicket_cost() == pytest.approx(3.0)


def test_rf_sample_stats_signs_and_wides():                                                      # rf17 rf18 rf19 rf20
    d = hand_deliveries().assign(x=[2.0, 0, 0, 0, 0, 0, 0], xr=[2.0, 0, 0, 0, 0, 0, 0], runs_bat=lambda t: t.runs_bat).assign(bat_pos=1)
    S = RF.sample_stats(d, cost=4.0).set_index(["side", "pid"])
    # batting: 4 faced balls for a (the wide is not one of them); residual is the plain mean, higher is better
    assert S.loc[("bat", "a"), "n"] == 4 and S.loc[("bat", "a"), "runs_residual"] == pytest.approx(0.5)
    assert S.loc[("bat", "a"), "raw_net"] == pytest.approx(0.0)                                 # mean(R - 4W) = (4 + 0 + 0 - 4) / 4
    assert S.loc[("bat", "a"), "strike_rate"] == pytest.approx(100.0)
    # bowling: x conceded 6 runs in 6 balls and a residual of +2/6 (bad for them): all three flip sign
    assert S.loc[("bowl", "x"), "economy"] == pytest.approx(-6.0)
    assert S.loc[("bowl", "x"), "runs_residual"] == pytest.approx(-2 / 6) and S.loc[("bowl", "x"), "full_residual"] == pytest.approx(-2 / 6)
    assert S.loc[("bowl", "x"), "raw_net"] == pytest.approx(-(6 - 4.0) / 6)
    assert S.loc[("bowl", "y"), "n"] == 1                                                         # a wide still counts against the bowler


# ---------------------------------------------------------------- stabilisation
def test_sb_match_table_keeps_exact_minimum_and_signs_bowlers():                                # sb01 sb02
    f = frame([dict(xr=1.0, match_id="m1")] * 2 + [dict(xr=3.0, match_id="m2")] * 2 + [dict(batter_pid="b", xr=5.0)] * 3)
    M = SB.match_table(f, "bat", "xr", minimum=4)
    assert list(M.pid.unique()) == ["a"]                                    # a has exactly 4 balls: kept (>=); b has 3: dropped
    assert sorted(zip(M.match_id, M.s, M.n)) == [("m1", 2.0, 2), ("m2", 6.0, 2)]
    B = SB.match_table(f, "bowl", "xr", minimum=1)                          # bowler x, all 7 balls (wides count): + is good for the bowler
    assert B.s.sum() == pytest.approx(-(2 * 1.0 + 2 * 3.0 + 3 * 5.0))


def test_sb_split_half_applies_spearman_brown_and_centres_each_season():                         # sb03 sb04
    H = pd.DataFrame(dict(pid=range(4), season=1, a=[1.0, 2.0, 3.0, 4.0], b=[1.0, 3.0, 2.0, 4.0]))
    r, rel, ceil = SB._from_halves(H)
    assert r == pytest.approx(0.8) and rel == pytest.approx(1.6 / 1.8) and ceil == pytest.approx(np.sqrt(1.6 / 1.8))
    # two seasons, no within-season association at all (r = 0), but one season sits 100 higher on both halves
    base = pd.DataFrame(dict(a=[1.0, -1.0, 1.0, -1.0], b=[1.0, 1.0, -1.0, -1.0]))
    H = pd.concat([base.assign(season=1, pid=range(4)), (base + 100).assign(season=2, pid=range(4, 8))], ignore_index=True)
    r, rel, ceil = SB._from_halves(H)
    assert r == pytest.approx(0.0, abs=1e-9) and ceil == 0.0


def _matches(n_players=4, n_matches=4, seed=None, season=1):
    rows = []
    for m in range(n_matches):
        for p in range(n_players):
            rows.append(dict(pid=f"p{p}", season=season, match_id=f"m{m}", n=5, s=float(p * 5 + (m % 2) * (p % 3) + m)))
    return pd.DataFrame(rows)


def test_sb_odd_even_splits_whole_matches_not_alternate_rows():                                  # sb05
    M = _matches()                                       # rows run match by match: 4 players per match
    r, rel, _ = SB.odd_even(M)
    P = np.array([[M[(M.pid == f"p{p}") & (M.match_id == f"m{m}")].s.iloc[0] / 5 for m in range(4)] for p in range(4)])
    a, b = P[:, [0, 2]].mean(1), P[:, [1, 3]].mean(1)
    assert r == pytest.approx(np.corrcoef(a - a.mean(), b - b.mean())[0, 1]) and np.isfinite(r)


def test_sb_random_split_puts_half_the_matches_in_each_half(monkeypatch):                         # sb06
    seen = []
    monkeypatch.setattr(SB, "_half_means", lambda M, in_a: seen.append(np.asarray(in_a).sum()) or pd.DataFrame(dict(pid=[0], season=[1], a=[0.0], b=[0.0])))
    M = _matches(n_players=1, n_matches=8)
    SB.random_split(M, np.random.default_rng(0))
    assert seen == [4]


def test_sb_jackknife_variance_is_the_variance_of_the_mean():                                    # sb11
    M = pd.DataFrame(dict(pid="p", season=1, match_id=["a", "b", "c"], n=1, s=[1.0, 2.0, 6.0]))
    F = SB.noise_and_mean(M, "jackknife")
    # one ball per match: var of the mean = sample variance / J = 7 / 3
    assert F.v.iloc[0] == pytest.approx(7 / 3) and F.ybar.iloc[0] == pytest.approx(3.0)
    C = SB.noise_and_mean(M, "cluster_hc0")                                       # sum of squared residuals / N^2 = 14 / 9
    assert C.v.iloc[0] == pytest.approx(14 / 9)


def test_sb_ceiling_uses_sample_variance_and_season_centring():                                  # sb12 sb14
    F = pd.DataFrame(dict(season=[1] * 4, ybar=[0.0, 2.0, 4.0, 6.0], v=[2.0] * 4))
    assert SB.ceiling_from_rows(F)["reliability"] == pytest.approx(1 - 2.0 / (20 / 3))       # ddof=1 variance of the means is 20/3
    G = pd.DataFrame(dict(season=[1, 1, 2, 2], ybar=[0.0, 2.0, 100.0, 102.0], v=[0.1] * 4))
    assert SB.ceiling_from_rows(G)["reliability"] == pytest.approx(1 - 0.1 / (4 / 3))        # era shift of 100 must not count as skill


def test_sb_ceiling_interval_has_its_bounds_the_right_way_round():                               # sb16
    rng = np.random.default_rng(1)
    rows = []
    for season in (1, 2):
        for p in range(40):
            skill = rng.normal(0, 1)
            for m in range(6):
                rows.append(dict(pid=f"p{p}", season=season, match_id=f"m{season}{m}", n=10, s=10 * (skill + rng.normal(0, 2))))
    E = SB.all_estimates(pd.DataFrame(rows), reps=20)
    for k in ("random", "balanced"):
        assert E[k]["ceiling_lo"] < E[k]["ceiling"] < E[k]["ceiling_hi"]


# ---------------------------------------------------------------- persistence
def test_ps_noise_floor_adds_b():                                                                 # ps02
    assert PS.noise_var(np.array([4.0]), a=2.0, gamma=1.0, b=0.5)[0] == pytest.approx(2.0 / 4 + 0.5)


def test_ps_drift_test_p_values_use_the_boundary_half_and_the_plus_one():                       # ps07 ps08
    rng = np.random.default_rng(3)
    n = np.full((60, 6), 200.0)
    y = PS.simulate(n, tau=0.05, q=0.01, a=2.0, gamma=1.0, b=1e-7, rng=rng)          # strong planted drift: a random walk, q = 0.01
    t = PS.lr_test(y, n, boot=3)
    from scipy.stats import chi2
    assert t["lr"] > 10 and t["q"] > 1e-3
    assert t["p_asymptotic"] == pytest.approx(0.5 * chi2.sf(t["lr"], 1), rel=1e-6, abs=0)
    assert t["p_boot"] == pytest.approx(1 / 4)            # no null draw reaches a likelihood ratio this large: (0 + 1) / (3 + 1), never 0


def test_ps_panel_drops_small_samples_and_batter_wides(monkeypatch):                              # ps14 ps19
    seen = {}
    d = frame([dict(), dict(faced=0, legal=0)])
    monkeypatch.setattr(PS.asof, "AsOf", lambda spec, k: None)
    monkeypatch.setattr(PS.context, "frame", lambda a: d)
    monkeypatch.setattr(PS.features, "demeaned", lambda f: f)

    def panel(dd, key, sign):
        seen["faced"] = list(dd.faced)
        return np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]), np.array([[10.0, 10.0], [50.0, 60.0], [20.0, 90.0]]), pd.Index(["p", "q", "r"])
    monkeypatch.setattr(PS.state_space, "panel", panel)
    y, n, idx = PS.panel_at(2020, "bat", minimum=30.0)
    assert seen["faced"] == [1]                                          # the wide is not a ball the batter faced
    assert list(idx) == ["q", "r"]                                       # p never reaches 30 and is dropped
    assert n.tolist() == [[50.0, 60.0], [0.0, 90.0]]                    # r's 20-ball season is zeroed out, the big ones stay
    PS.panel_at(2020, "bowl", minimum=30.0)
    assert seen["faced"] == [1, 0]                                       # bowlers keep wides


def test_ps_lag_covariance_needs_both_seasons_and_the_lag_contrast_uses_lags_4_and_5(monkeypatch):    # ps15 ps16
    T = 7
    c = np.array([1.0, 2.0, 3.0, 1.0, 5.0, 2.0, 4.0])
    y = np.tile(c, (8, 1))
    n = np.full((8, T), 100.0)
    n[6:, 1] = 0.0                                                       # players 6 and 7 miss season 1: they appear in neither pair using it
    n[0, :] = 100.0
    C = PS.lag_covariance(y, n, minimum=60.0, lags=(1,))
    row = C[(C.lag == 1) & (C.t == 0)]
    assert sorted(row.pid) == [0, 1, 2, 3, 4, 5]
    # lag-1 pair (t=0): product c0 * c1 = 2 ; model-free table over all lags
    n = np.full((8, T), 100.0)
    LT = PS.lag_table(y, n, draws=4).set_index("statistic")
    prods = lambda L: [c[t] * c[t + L] for t in range(T - L)]
    lag1 = np.mean(prods(1))
    lag45 = np.mean(prods(4) + prods(5))                                  # rows are pooled: 3 lag-4 pairs and 2 lag-5 pairs
    assert LT.covariance["lag1"] == pytest.approx(lag1) and LT.covariance["lag1_minus_lag45"] == pytest.approx(lag1 - lag45)


def test_ps_forecast_level_variance_includes_the_drift_step(monkeypatch):                        # ps17
    tau, q, a, g, b = 0.3, 0.0123, 2.0, 1.0, 0.01
    y = np.array([[0.2, 0.1], [0.0, 0.0]])
    n = np.array([[100.0, 100.0], [0.0, 0.0]])                                # second player never observed
    monkeypatch.setattr(PS, "panel_at", lambda k, side: (y, n, pd.Index(["p", "u"])))
    monkeypatch.setattr(PS, "fit", lambda y_, n_, q0: (np.log([tau, q, a]).tolist() + [g, np.log(b)], 0.0))
    F = PS.forecast_panel(2020, "bat")
    m, P, _ = PS.kalman(y, n, tau ** 2, q, a, g, b)
    assert F.level_var["p"] == pytest.approx(P[0] + q) and F.level_var["u"] == pytest.approx(tau ** 2 + q)


# ---------------------------------------------------------------- marcel
def test_mc_history_sums_centre_signs_and_lags(monkeypatch):                                      # mc04 mc05 mc11
    rows = []
    for season in (2018, 2019):
        rows += [dict(season=season, batter_pid="a", bowler_pid="x", xr=2.0, x=6.0), dict(season=season, batter_pid="b", bowler_pid="y", xr=0.0, x=0.0)]
    monkeypatch.setattr(MC.asof, "AsOf", lambda spec, k: None)
    monkeypatch.setattr(MC.context, "frame", lambda a: frame(rows))
    H = MC.history_sums(seasons=[2020], back=2).set_index(["side", "pid", "j"])
    # xr is centred within league x season x phase (mean 1): a is +1, b is -1; x is centred too (mean 3): a +3, b -3
    assert H.loc[("bat", "a", 2019), "lag"] == 1 and H.loc[("bat", "a", 2018), "lag"] == 2 and H.loc[("bat", "a", 2019), "tgt"] == 2020
    assert H.loc[("bat", "a", 2019), "xr"] == pytest.approx(1.0) and H.loc[("bat", "b", 2019), "xr"] == pytest.approx(-1.0)
    assert H.loc[("bat", "a", 2019), "x"] == pytest.approx(3.0)
    assert H.loc[("bat", "a", 2019), "w"] == 1.0
    # bowlers are signed so that + is good for them: x conceded +1 above average, so their history is -1
    assert H.loc[("bowl", "x", 2019), "xr"] == pytest.approx(-1.0) and H.loc[("bowl", "y", 2019), "xr"] == pytest.approx(1.0)


def test_mc_forecast_weights_unlisted_lags_at_zero():                                              # mc15
    H = pd.DataFrame(dict(tgt=2020, side="bat", pid="a", lag=[1, 3], xr=[10.0, 1000.0], w=[10.0, 1000.0]))
    f = MC.forecast_rows(H, {1: 1}, 10.0)
    assert f.iloc[0] == pytest.approx(10 / (10 + 10))


def test_mc_attach_demeans_and_gives_a_player_without_history_the_ballast_mean():                 # mc08 mc09
    H = pd.DataFrame(dict(tgt=2020, side="bat", pid=["p1", "p2", "p9"], lag=1, xr=[50.0, 70.0, 5000.0], w=10.0))
    D = pd.DataFrame(dict(side="bat", season=2020, pid=["p1", "p2", "p3"]), index=[10, 11, 12])      # p3 has no history
    out = MC.attach(D, H, {1: 1}, {("bat", 2020): 10.0}, "xr")
    raw = np.array([50 / 20, 70 / 20, 0.0])                                                          # no history -> 0 (the average player)
    assert list(out) == pytest.approx(list(raw - raw.mean()))
    assert out.mean() == pytest.approx(0.0, abs=1e-12)


def test_mc_choose_n0_picks_the_best_ballast_from_the_two_previous_seasons(monkeypatch):           # mc06
    D = pd.DataFrame([dict(side=sd, season=s, pid=i, y_runs=float(i)) for sd in ("bat", "bowl") for s in range(2014, 2018) for i in range(5)])
    monkeypatch.setattr(MC, "attach", lambda D_, H, w, n0s, comp: D_.y_runs if set(n0s.values()) == {400} else -D_.y_runs)
    chosen = MC.choose_n0(D, None, MC.WEIGHTS["5/4/3"], "y_runs", "xr")
    assert chosen == {(sd, s): 400 for sd in ("bat", "bowl") for s in (2016, 2017)}


def test_mc_targets_need_60_balls_and_are_centred(monkeypatch):                                   # mc12 mc13
    monkeypatch.setattr(MC.asof, "AsOf", lambda spec, k: None)
    monkeypatch.setattr(MC.context, "frame", lambda a: frame([dict()]))
    def targets(t, side):
        T = pd.DataFrame(dict(n=[59, 60, 100], y_runs=[100.0, 1.0, 3.0], y_wk=[0.0, 2.0, 6.0], y_full=[0.0, 5.0, 7.0]), index=["p1", "p2", "p3"])
        return T.rename_axis(None)
    monkeypatch.setattr(MC.features, "targets", targets)
    D = MC.targets(seasons=[2020])
    b = D[D.side == "bat"].set_index("pid")
    assert list(b.index) == ["p2", "p3"]                                                          # 59 balls is below the floor
    assert list(b.y_runs) == [-1.0, 1.0] and list(b.y_wk) == [-2.0, 2.0] and list(b.y_full) == [-1.0, 1.0]


# ---------------------------------------------------------------- wicketfc
def test_wf_permutation_p_has_the_plus_one_and_shuffles_within_side_and_season():                  # wf02 wf03
    rng = np.random.default_rng(0)
    x = np.arange(30.0)
    E = pd.DataFrame(dict(side="bat", season=1, x=x, y=x * 2.0))
    assert WF.permutation_p(E, "x", "y", draws=20) == pytest.approx(1 / 21)                      # a perfect forecast: p is 1/(draws+1), not 0
    # two groups whose levels differ by 10 with independent noise inside each. The real correlation is driven by the group
    # level; shuffling within a group keeps that, so the real r is typical of the null (p large). Shuffling across groups kills it.
    n = 40
    g = np.repeat([0, 1], n)
    E = pd.DataFrame(dict(side="bat", season=g + 1, x=10.0 * g + rng.normal(size=2 * n), y=10.0 * g + rng.normal(size=2 * n)))
    assert WF.permutation_p(E, "x", "y", draws=200) > 0.2


def _stub_primary_wf(monkeypatch, p_by_side, boot_d=0.05):
    monkeypatch.setattr(WF, "correlation", lambda g, col, target="y_wk", draws=0: (0.5, 0.2, 0.8))
    monkeypatch.setattr(WF, "permutation_p", lambda g, col, target="y_wk", draws=0, seed=0: p_by_side[g.side.iloc[0]])
    monkeypatch.setattr(WF, "bootstrap_two_way", lambda g, f, draws=0: pd.DataFrame(dict(d=np.full(10, boot_d))))


def test_wf_primary_holm_and_complexity_rule_gain_margin(monkeypatch):                             # wf07 wf10
    y = np.arange(1.0, 9.0)
    m1 = np.array([1, 3, 2, 5, 4, 7, 6, 8.0])
    m2_close = np.array([1, 3, 2, 5, 4, 6, 7, 8.0])             # one swap better than m1: a paired gain of 0.024, below 0.03
    m2_exact = y.copy()                                          # r = 1: gain of > 0.03
    gain = lambda m2: np.corrcoef(m2, y)[0, 1] - np.corrcoef(m1, y)[0, 1]
    assert 0 < gain(m2_close) < 0.03 < gain(m2_exact)
    E = pd.DataFrame(dict(side=["bat"] * 8 + ["bowl"] * 8, season=1, pid=list(range(8)) * 2, y_wk=list(y) * 2, m1=list(m1) * 2, m2=list(m2_close) + list(m2_exact)))
    _stub_primary_wf(monkeypatch, {"bat": 0.01, "bowl": 0.04})
    R = WF.primary(E, draws=2, perms=2).set_index("side")
    assert R.p_holm["bat"] == pytest.approx(0.02) and R.p_holm["bowl"] == pytest.approx(0.04)     # Holm: 0.01 * 2, not 0.01
    assert R.supported.all()
    assert not R.m2_kept_over_m1["bat"] and R.m2_kept_over_m1["bowl"]                              # a 0.01 gain is not worth the complexity


def test_wf_correlation_interval_is_95_percent(monkeypatch):                                       # wf08
    monkeypatch.setattr(WF, "bootstrap_two_way", lambda g, f, draws=0: pd.DataFrame(dict(r=np.linspace(0, 1, 1001))))
    E = pd.DataFrame(dict(pid=range(5), season=1, m=[1.0, 2, 3, 4, 5], y_wk=[1.0, 2, 3, 5, 4]))
    r, lo, hi = WF.correlation(E, "m")
    assert lo == pytest.approx(0.025) and hi == pytest.approx(0.975)


# ---------------------------------------------------------------- calibration
def _cal_inputs():
    E = pd.DataFrame(dict(side="bat", season=2020, pid=["p1", "p2", "p3"], y_runs=[0.3, -0.2, 0.1], n=[100.0, 200.0, 50.0]))
    F = pd.DataFrame(dict(k=2019, side="bat", pid=["p1", "p2"], mean=[0.4, 0.0], level_var=[0.01, 0.02], tau=0.3, q=0.01, a=2.0, gamma=1.0, b=0.001))
    return E, F


def test_cb_predictive_scales_centres_and_fills_unseen_players():                                  # cb03 cb05 cb06 cb12 cb13
    E, F = _cal_inputs()
    M = CB.predictive(E, F).set_index("pid")
    mean = np.array([0.4, 0.0, 0.0])                       # the player with no history has level 0 (the average)
    assert list(M["mean"]) == pytest.approx(list(mean))
    assert list(M.mu) == pytest.approx(list(mean - mean.mean()))
    lv = np.array([0.01, 0.02, 0.3 ** 2 + 0.01])           # unseen player: the prior tau^2 + q
    noise = 2.0 / np.array([100.0, 200.0, 50.0]) + 0.001
    assert list(M.sd) == pytest.approx(list(np.sqrt(lv + noise)))
    assert list(M.z) == pytest.approx(list((E.y_runs.values - (mean - mean.mean())) / np.sqrt(lv + noise)))


def test_cb_student_t_log_score_has_the_stated_standard_deviation():                               # cb11
    y = np.linspace(-1500, 1500, 3_000_001)
    for sd in (1.0, 2.5):
        dens = np.exp(CB.log_score(y, 0.0, sd, df=5))
        assert np.trapz(dens, y) == pytest.approx(1.0, abs=1e-4)
        assert np.sqrt(np.trapz(y ** 2 * dens, y)) == pytest.approx(sd, rel=2e-3)


# ---------------------------------------------------------------- dependence
def _ball_frame():
    """Batter a: 7 balls in overs 0 (3 balls) and 1 (4 balls), given SHUFFLED. Batter c: 6 balls. Batter e: 5 balls (too few).
    One wide to a (not faced). xr of a's balls is 1..7 in play order, identifiable from the value alone."""
    base = dict(league="ipl", match_id="m1", innings=1, season=2017, faced=1, is_chase=0, ball_in_over=0, balls_left=60, wkts_before=0,
                need=0.0, rrr=0.0, league_code=0, runs_bat=0, is_boundary=0, W=0, bowler_pid="x", xr=0.0)
    rows = []
    play = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (1, 3)]
    for i, (ov, bi) in enumerate(play):
        rows.append(dict(base, batter_pid="a", over=ov, ball_idx=bi, xr=float(i + 1), runs_bat=int(i in (2, 3)) * 4, is_boundary=int(i in (2, 3)), W=int(i == 6)))
    rows.append(dict(base, batter_pid="a", over=0, ball_idx=1, faced=0, xr=99.0))                       # a wide: no ball faced
    for i in range(6):
        rows.append(dict(base, batter_pid="c", over=i // 6, ball_idx=i, xr=2.0, runs_bat=1))
    for i in range(5):
        rows.append(dict(base, batter_pid="e", over=0, ball_idx=i, xr=5.0))
    f = pd.DataFrame(rows)
    return f.iloc[np.random.default_rng(0).permutation(len(f))].reset_index(drop=True)


def test_dp_build_residuals_ordering_and_filters(monkeypatch):                                    # dp11 dp12 dp13 dp14 dp15 dp16 dp18 dp19
    f = _ball_frame()
    monkeypatch.setattr(DP.asof, "AsOf", lambda spec, k: None)
    monkeypatch.setattr(DP.context, "frame", lambda a: f)
    monkeypatch.setattr(DP, "player_effects", lambda spec, d, k: pd.DataFrame(dict(bat_eff={"a": 0.5, "c": 0.0}, bowl_eff={"x": 0.0})))
    monkeypatch.setattr(DP.features, "history", lambda h, side: (pd.DataFrame(dict(bnd={"a": 0.1, "c": 0.0}, wk={"a": 0.3, "c": -0.2})), None))
    d = DP.build(seasons=[2017])
    assert set(d.batter_pid) == {"a", "c"}                                                      # 5 balls is under the 6-ball minimum
    assert (d.faced == 1).all() and len(d) == 13                                                 # the wide is gone
    a = d[d.batter_pid == "a"]
    assert list(a.bf) == list(range(7)) and list(a.xr) == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]  # over first, then ball within the over
    # runs residual: (xr - batter effect), then minus the mean over everyone at the same number of balls already faced
    e_a = np.array([1, 2, 3, 4, 5, 6, 7.0]) - 0.5
    mean_bf = np.r_[(e_a[:6] + 2.0) / 2, e_a[6]]
    assert list(a.e_runs) == pytest.approx(list(e_a - mean_bf))
    assert list(d[d.batter_pid == "c"].e_runs) == pytest.approx(list(2.0 - mean_bf[:6]))
    assert d.dot_c.mean() == pytest.approx(0.0, abs=1e-12) and d.is_dot.mean() > 0           # the dot indicator is centred
    # the dismissal rate is the NEGATIVE of the (good-for-the-batter) history value
    assert list(a.bwk.unique()) == [-0.3] and list(d[d.batter_pid == "c"].bwk.unique()) == [0.2]
    # with 13 balls the boosted classifiers cannot split (400-ball leaves): probabilities are the base rates, residual = outcome - rate
    assert list(d.e_bnd) == pytest.approx(list(d.is_boundary - d.is_boundary.mean()), abs=1e-6)
    assert list(d.e_wkt) == pytest.approx(list(d.W - d.W.mean()), abs=1e-6)


def test_dp_dismissal_series_pairs_each_ball_with_the_previous_balls_dot():                       # dp17
    d = pd.DataFrame(dict(grp=["g1"] * 4 + ["g2"] * 3, e_runs=np.arange(7.0), e_bnd=np.arange(7.0) * 10, e_wkt=np.arange(7.0) * 100,
                          dot_c=np.arange(7.0) * 1000))
    x, y, g = DP.series(d)["dismissal_after_dot"]
    assert list(x) == [100.0, 200.0, 300.0, 500.0, 600.0]                    # residual of ball t ...
    assert list(y) == [0.0, 1000.0, 2000.0, 4000.0, 5000.0]                   # ... against the dot indicator of ball t-1, within a batter-innings
    assert list(g) == ["g1"] * 3 + ["g2"] * 2


def test_dp_excess_is_positive_for_streaky_sequences_and_negative_for_alternating_ones():          # dp08
    g = np.repeat(np.arange(12), 10)
    streaky = np.tile([1.0] * 5 + [-1.0] * 5, 12)
    alternating = np.tile([1.0, -1.0] * 5, 12)
    p, ex = DP.permutation_p(g, streaky, draws=199)
    assert ex > 0.3 and p < 0.05
    p, ex = DP.permutation_p(g, alternating, draws=199)
    assert ex < -0.3 and p < 0.05


# ---------------------------------------------------------------- intent
def test_in_history_axes_ability_intent_ballast_lags_and_fill():                                   # in04 in05 in06 in12
    H = pd.DataFrame(dict(tgt=2020, side="bat", pid=["a", "a", "a", "a", "b"], lag=[1, 2, 3, 4, 1], xr=[3.0, 6.0, 9.0, 1000.0, 1.0],
                          wk=[1.0, 2.0, 3.0, 1000.0, 0.0], w=[100.0, 100.0, 100.0, 100.0, 100.0]))
    W = IN.history_axes(H).set_index("pid")
    assert "ability_lag4" not in W and "intent_lag4" not in W
    assert W.loc["a", "ability_lag1"] == pytest.approx((3 + 1) / (100 + 400)) and W.loc["a", "intent_lag1"] == pytest.approx((3 - 1) / (100 + 400))
    assert W.loc["a", "ability_lag3"] == pytest.approx(12 / 500) and W.loc["a", "intent_lag3"] == pytest.approx(6 / 500)   # lag 3 is kept
    assert W.loc["b", "ability_lag2"] == 0.0 and W.loc["b", "intent_lag3"] == 0.0                   # no history: zero, not one


def test_in_tradeoff_partials_out_past_intent_with_5_4_3_weights_and_reduction_is_positive():     # in07 in09
    rng = np.random.default_rng(0)
    n = 400
    i1, i2, i3 = rng.normal(size=(3, n))
    past = 5 * i1 + 4 * i2 + 3 * i3
    E = pd.DataFrame(dict(season=1, side="bat", pid=range(n), runs_fc=past + rng.normal(0, 0.3, n), y_wk=past + rng.normal(0, 0.3, n)))
    hist = pd.DataFrame(dict(season=1, side="bat", pid=range(n), intent_lag1=i1, intent_lag2=i2, intent_lag3=i3))
    pt, b = IN.tradeoff(E, hist, draws=3)
    assert pt["raw"] > 0.99 and abs(pt["partial"]) < 0.2                      # past intent explains the whole trade-off ...
    assert pt["reduction"] > 0.8                                                # ... so conditioning on it removes most of it (positive)


def test_in_reliability_is_centred_within_league_and_season():                                      # in10
    rng = np.random.default_rng(0)
    rows = []
    for s, off in ((1, 0.0), (2, 50.0)):
        for p in range(40):
            rows.append(dict(pid=p + 100 * s, season=s, league="x", m_A=off + rng.normal(), m_B=off + rng.normal()))
    r, lo, hi, _ = IN.reliability(pd.DataFrame(rows), "m", draws=5)
    assert abs(r) < 0.3                                                         # no skill; a 50-point era gap must not look like repeatability


# ---------------------------------------------------------------- dismissal
def _ds_rows(bowler, league, season, legal, kinds, batter="b0", wides=0, noballs=0):
    """`legal` legal balls by a bowler in one league-season; kinds = the dismissal kinds among them (one per ball, from the first)."""
    rows = []
    for i in range(legal):
        k = kinds[i] if i < len(kinds) else None
        rows.append(dict(bowler_pid=bowler, batter_pid=batter, league=league, season=season, legal=1, faced=1, W=int(k in ("bowled", "lbw", "caught")),
                         out_kind=k, out_pid=batter if k else None))
    rows += [dict(bowler_pid=bowler, batter_pid=batter, league=league, season=season, legal=0, faced=0, W=0, out_kind=None, out_pid=None)] * wides
    rows += [dict(bowler_pid=bowler, batter_pid=batter, league=league, season=season, legal=0, faced=1, W=0, out_kind=None, out_pid=None)] * noballs
    return rows


def test_ds_cv_mixture_hand_values_truncation_and_recovery():                                       # ds03 ds04
    E = [100.0, 100.0]
    # m = 2, squared residuals 6400 each, less m E = 200: (2 * 6200) / (2 * 100^2) = 0.62 ; CV = sqrt(0.62) / 2
    assert DS.cv_mixture([120, 280], E) == pytest.approx(np.sqrt(0.62) / 2)
    assert DS.cv_mixture([100, 100], E) == 0.0                                                      # no spread beyond Poisson: negative variance -> 0
    rng = np.random.default_rng(0)
    Ex = np.full(20000, 50.0)
    theta = rng.gamma(1 / 0.09, 2.0 * 0.09, len(Ex))                                                 # planted mean 2, CV 0.3
    assert DS.cv_mixture(rng.poisson(Ex * theta), Ex) == pytest.approx(0.3, abs=0.03)


def test_ds_kind_flags_only_classify_credited_wickets():                                            # ds07
    d = pd.DataFrame(dict(W=[1, 0, 1, 1], out_kind=["bowled", "caught", "caught", "run out"], out_pid=["b", "b", "b", "b"], batter_pid=["b"] * 4))
    assert list(DS.kind_flags(d).cls) == ["c", "", "s", ""]
    assert list(DS.kind_flags(d, who="batter").cls) == ["c", "s", "s", ""]               # for batters it is whoever was marked out


def test_ds_bowler_table_expected_counts_use_league_season_rates():                                # ds08 ds09 ds24
    rows = (_ds_rows("X", "ipl", 2019, 10, ["bowled", "bowled"]) + _ds_rows("Y", "ipl", 2019, 10, ["caught"])
            + _ds_rows("X", "ipl", 2020, 10, ["caught"]) + _ds_rows("Y", "ipl", 2020, 30, ["bowled", "lbw"], wides=4))
    t = DS.bowler_table(pd.DataFrame(rows), min_balls=1).set_index("pid")
    # 2019: 20 balls, 2 controllable and 1 shared -> rates .10 and .05.  2020: 40 balls, 2 controllable and 1 shared -> .05 and .025
    assert t.loc["X", ["Oc", "Os"]].tolist() == [2, 1] and t.loc["Y", ["Oc", "Os"]].tolist() == [2, 1]
    assert t.loc["X", "Ec"] == pytest.approx(10 * .10 + 10 * .05) and t.loc["X", "Es"] == pytest.approx(10 * .05 + 10 * .025)
    assert t.loc["Y", "Ec"] == pytest.approx(10 * .10 + 30 * .05) and t.loc["Y", "Es"] == pytest.approx(10 * .05 + 30 * .025)
    assert t.loc["Y", "n"] == 40                                                                    # wides are not legal balls
    # batters: exposure is balls FACED, so a wide bowled to them adds nothing
    bt = DS.bowler_table(pd.DataFrame(_ds_rows("X", "ipl", 2019, 10, ["bowled"], batter="B", wides=5, noballs=3)), who="batter", min_balls=1)
    assert bt.n.iloc[0] == 13 and bt.Oc.iloc[0] == 1                                                # a no-ball is faced (not legal); a wide is neither


def test_ds_forecast_panel_predictors_count_only_bowled_and_lbw_and_shrink_with_the_binomial_variance():    # ds13 ds15
    from t20skill.stats import shrink
    rows = []
    for i in range(25):
        kinds = ["bowled"] * (6 * (i % 5)) + ["lbw"] * (5 * (i % 2)) + ["caught"] * (4 * (i % 3))
        rows += _ds_rows(f"b{i}", "ipl", 2019, 100, kinds) + _ds_rows(f"b{i}", "ipl", 2020, 60, ["caught"] * (i % 4) + ["bowled"] * (i % 2))
    P = DS.forecast_panel(pd.DataFrame(rows), seasons=[2020]).set_index("pid").reindex([f"b{i}" for i in range(25)])
    ctrl = np.array([6 * (i % 5) + 5 * (i % 2) for i in range(25)], float)
    allw = np.array([6 * (i % 5) + 5 * (i % 2) + 4 * (i % 3) for i in range(25)], float)
    n = np.full(25, 100.0)
    mu_c, mu_a = ctrl.sum() / n.sum(), allw.sum() / n.sum()
    assert list(P.a) == pytest.approx(list(shrink(ctrl, n, mu_c * (1 - mu_c))), rel=1e-4)
    assert list(P.b) == pytest.approx(list(shrink(allw, n, mu_a * (1 - mu_a))), rel=1e-4)
    y = np.array([(i % 4 + i % 2) / 60 for i in range(25)])
    assert list(P.y) == pytest.approx(list(y - y.mean()), abs=1e-5)


def test_ds_permutation_null_pairs_controllable_counts_with_controllable_expectations(monkeypatch):  # ds17
    rows = []
    for i in range(6):
        rows += _ds_rows(f"p{i}", "ipl", 2019 + i % 2, 50 + 10 * i, ["bowled"] * (i + 1) + ["caught"] * (6 - i))
    d = pd.DataFrame(rows)
    tab = DS.bowler_table(d, min_balls=1)
    monkeypatch.setattr(DS, "permute_within_strata", lambda stratum, label, rng: label)           # an identity shuffle: the null IS the observed statistic
    null = DS.permutation_null(d, tab, draws=2)
    assert list(null) == pytest.approx([DS._h1_stat(tab)["diff"]] * 2)


def test_ds_h2_difference_is_controllable_minus_all_and_uses_the_two_way_bootstrap(monkeypatch):    # ds19 ds20
    rng = np.random.default_rng(0)
    y = rng.normal(size=100)
    panel = pd.DataFrame(dict(pid=range(100), season=1, a=y, b=rng.normal(size=100), y=y))
    s = DS._h2_stat(panel)
    assert s["ra"] == pytest.approx(1.0) and s["diff"] == pytest.approx(s["ra"] - s["rb"]) and s["diff"] > 0.7
    called = []
    monkeypatch.setattr(DS, "bootstrap_two_way", lambda g, f, draws=0: called.append("two-way") or pd.DataFrame(dict(diff=np.linspace(0, 1, 11))))
    monkeypatch.setattr(DS, "bootstrap", lambda *a, **k: called.append("player") or pd.DataFrame(dict(diff=np.linspace(0, 1, 11))))
    DS.h2(panel, draws=5)
    assert called == ["two-way"]


def test_ds_equal_cv_simulation_plants_the_stated_cv_and_needs_both_conditions_to_declare(monkeypatch):    # ds21 ds22
    tab = pd.DataFrame(dict(pid=range(4000), Ec=np.full(4000, 80.0), Es=np.full(4000, 80.0)))
    seen = []
    def fake(margin_diff, lo):
        def h1(f, draws=0):
            seen.append(DS.cv_mixture(f.Oc, f.Ec))
            return dict(diff=margin_diff), lo, 0.0, 0.0, 0.0, None
        return h1
    monkeypatch.setattr(DS, "h1", fake(0.2, 0.1))
    mean_diff, share = DS.simulate_size(tab, cv=0.3, sims=3)
    assert np.mean(seen) == pytest.approx(0.3, abs=0.03) and share == 1.0                             # the planted CV is 0.3, not 0.55
    monkeypatch.setattr(DS, "h1", fake(0.2, -0.1))
    assert DS.simulate_size(tab, cv=0.3, sims=3)[1] == 0.0                                           # big estimate but interval includes 0: not declared
    monkeypatch.setattr(DS, "h1", fake(0.01, 0.1))
    assert DS.simulate_size(tab, cv=0.3, sims=3)[1] == 0.0                                           # interval above 0 but estimate under the margin


# ---------------------------------------------------------------- toss
def _toss_sim(nv=24, ns=5, per=4, sd=0.8, seed=0, extra_league=False):
    """Venues with a known random intercept (SD 0.8) split over two leagues; toss decisions are coin flips."""
    from scipy.special import expit
    rng = np.random.default_rng(seed)
    u = rng.normal(0, sd, nv)
    rows = []
    for v in range(nv):
        lg = ("ipl", "bbl")[v % 2]
        for s in range(2010, 2010 + ns):
            for _ in range(per):
                rows.append(dict(league=lg, season=s, venue_c=f"v{v:03d}", chase_win=float(rng.random() < expit(0.2 * (lg == "ipl") + u[v])),
                                 field=float(rng.random() < .5), toss_win=float(rng.random() < .5)))
    if extra_league:                                                   # a league that was played in one season only
        rows += [dict(league="xyz", season=2010, venue_c="z1", chase_win=float(i % 2), field=float(i % 3 == 0), toss_win=1.0) for i in range(20)]
    d = pd.DataFrame(rows)
    d["date"] = pd.to_datetime(d.season.astype(str) + "-01-01") + pd.to_timedelta(np.arange(len(d)) % 300, "D")
    d["match_id"] = np.arange(len(d)).astype(str)
    return d.sort_values(["league", "date", "match_id"]).reset_index(drop=True)


def test_ts_boundary_lrt_p_and_gain_hand_values():                                                    # ts05 ts06 ts08
    from scipy.stats import chi2
    assert TS.lrt_p(-100.0 + 1.92073, -100.0) == pytest.approx(0.025, abs=1e-4)                       # 2 * 1.92 = 3.84: half of the 5% tail
    assert TS.lrt_p(-100.0, -100.0) == 1.0 and TS.lrt_p(-100.0, -99.0) == 1.0
    assert TS.lrt_p(-95.0, -100.0) == pytest.approx(0.5 * chi2.sf(10.0, 1))
    p = np.array([0.7, 0.7, 0.2, 0.2])
    field = np.array([1.0, 0.0, 1.0, 0.0])
    # fielding wins with the chase-win probability p, batting first with 1 - p; the gain is what the better choice adds over the one made
    assert list(TS.gain(p, field)) == pytest.approx([0.0, 0.4, 0.6, 0.0])


def test_ts_load_sample_codes_chase_field_and_toss_win(monkeypatch, tmp_path):                       # ts12 ts13
    mk = lambda mid, tw, dec, win, res=None: dict(match_id=mid, league="ipl", date=pd.Timestamp("2020-04-01"), fit_ok=True, result=res, toss_winner=tw,
                                                     toss_decision=dec, winner_c=win, venue_c="V", season=2020)
    m = pd.DataFrame([mk("m1", "Team A", "field", "Team B"),                 # chase (Team B bat 2nd) won; toss winner fielded and lost
                      mk("m2", "Team A", "bat", "Team A"),                   # chase lost; toss winner batted and won
                      mk("m3", "Delhi Daredevils", "field", "Delhi Capitals"),   # renamed team: the toss winner won, by the second-innings team
                      mk("m4", "Team A", "bat", "Team A", res="tie")])        # a tie is not decisive
    b = pd.DataFrame(dict(match_id=["m1", "m2", "m3", "m4"] * 2, league="ipl", innings=[1] * 4 + [2] * 4,
                          bat_team=["Team A", "Team A", "Team B", "Team A", "Team B", "Team B", "Delhi Capitals", "Team B"]))
    m.to_parquet(tmp_path / "matches_all.parquet"); b.to_parquet(tmp_path / "all_leagues.parquet")
    monkeypatch.setattr(TS, "DERIVED", tmp_path)
    s = TS.load_sample().set_index("match_id")
    assert list(s.index) == ["m1", "m2", "m3"]
    assert s.chase_win.to_dict() == {"m1": 1.0, "m2": 0.0, "m3": 1.0}
    assert s.field.to_dict() == {"m1": 1.0, "m2": 0.0, "m3": 1.0}
    assert s.toss_win.to_dict() == {"m1": 0.0, "m2": 1.0, "m3": 1.0}


def test_ts_restrict_keeps_venues_with_exactly_the_minimum():                                        # ts14
    d = pd.DataFrame(dict(venue_c=["a", "a", "b", "b", "b", "c"], chase_win=1.0))
    assert sorted(TS.restrict(d, 2).venue_c.unique()) == ["a", "b"] and sorted(TS.restrict(d, 3).venue_c.unique()) == ["b"]


def test_ts_negative_control_is_centred_on_one_half():                                                # ts19
    g = pd.DataFrame(dict(L_x=1.0, a=np.linspace(-1, 1, 8), field=[1.0, 1, 1, 1, 0, 0, 0, 0], toss_win=[1.0, 0, 1, 0, 1, 1, 1, 1]))
    out = TS._stat(g, ["L_x"], False)
    assert out["negctrl"] == pytest.approx((0.5 + 1.0) / 2 - 0.5)                                       # fielders won .5, batters 1: mean .75, minus .5


def test_ts_loso_probability_follows_the_venue_effect_and_analyse_gain_definitions():                # ts11 ts20 ts22 ts25
    d = _toss_sim(extra_league=True)
    r = TS.analyse(d, 3, boot=False, placebo=True)
    assert r["status"] == "ok" and r["dropped_no_other_season"] == 20            # the one-season league cannot be estimated out of season
    f = r["frame"]
    assert "xyz" not in set(f.league)
    # the predictive probability must carry the venue: a venue with a big planted intercept has a clearly higher p, so p tracks a
    assert np.corrcoef(f.p, f.a)[0, 1] > 0.7 and f.groupby("league").p.nunique().min() > 10
    q = np.maximum(f.p, 1 - f.p)
    assert list(f.gain_always) == pytest.approx(list(q - f.p)) and list(f.gain_coin) == pytest.approx(list(q - 0.5))
    assert list(f.gain) == pytest.approx(list(TS.gain(f.p.values, f.field.values)))
    # the placebo advantage is that of the NEXT match in the same league
    for lg, g in f.groupby("league"):
        assert list(g.an.iloc[:-1]) == pytest.approx(list(g.a.iloc[1:])) and np.isnan(g.an.iloc[-1])


def test_ts_verdict_holm_assignment_and_hypothesis_rules():                                           # ts15 ts16 ts17 ts18 ts21
    base = dict(lrt_p=1e-4, slope_p=1e-4, gain_p=1e-4, sigma=0.3, slope=0.4, slope_lo=0.1, gain=0.02, gain_lo=0.01)
    v = TS.verdict(base)
    assert v["h1"] and v["h2"] and v["h3"] and v["verdict"].startswith("success")
    # each p-value goes to its own hypothesis in Holm: 0.001 / 0.03 / 0.5 -> 0.003, 0.06, 0.5, and only the first is rejected
    v = TS.verdict(dict(base, lrt_p=0.001, slope_p=0.03, gain_p=0.5))
    assert v["holm_p"] == pytest.approx([0.003, 0.06, 0.5]) and (v["h1"], v["h2"], v["h3"]) == (True, False, False)
    # H1 needs BOTH the significant LRT and sigma >= 0.20
    assert not TS.verdict(dict(base, sigma=0.1))["h1"] and not TS.verdict(dict(base, lrt_p=0.5))["h1"]
    assert not TS.verdict(dict(base, lrt_p=0.5, sigma=0.5))["h1"]
    # H2 needs a positive slope AND a lower bound above zero; H3 needs the 0.01 margin AND a lower bound above zero
    assert not TS.verdict(dict(base, slope_lo=-0.1))["h2"] and not TS.verdict(dict(base, slope=-0.4, slope_lo=0.1))["h2"]
    assert not TS.verdict(dict(base, gain=0.005))["h3"] and not TS.verdict(dict(base, gain_lo=-0.001))["h3"]
    # success needs H1 and H2 together
    v = TS.verdict(dict(base, slope_lo=-0.1))
    assert v["h1"] and not v["h2"] and v["verdict"].startswith("failure: venues differ")
    v = TS.verdict(dict(base, lrt_p=0.5))
    assert not v["h1"] and v["h2"] and v["verdict"].startswith("failure: no detectable")
