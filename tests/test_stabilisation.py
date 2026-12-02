"""Plan I37, positive control: planted skill, match and ball noise with a known ceiling."""
import numpy as np
import pandas as pd
import pytest

from t20skill import stabilisation as S


def simulate(seed, players=500, seasons=6, sd_skill=0.08, sd_match=0.10, sd_ball=1.5):
    """Match table with a known truth. The ceiling is sd(skill) / sd(observed season mean), from the planted values."""
    rng = np.random.default_rng(seed)
    skill = rng.normal(0, sd_skill, players)
    rows, truth_num, truth_den = [], [], []
    for p in range(players):
        for s in range(seasons):
            J = int(rng.integers(5, 15)); n = rng.integers(4, 40, J)
            ids = rng.choice(60, J, replace=False)                 # a season has 60 matches; a player appears in only some of them
            eff = rng.normal(0, sd_match, J)
            z = n * (skill[p] + eff) + np.sqrt(n) * sd_ball * rng.normal(size=J)
            rows += [(p, 2017 + s, f"{s}-{ids[j]:03d}", z[j], n[j]) for j in range(J)]
            if n.sum() >= 60:
                truth_den.append(z.sum() / n.sum())
    M = pd.DataFrame(rows, columns=["pid", "season", "match_id", "s", "n"])
    tot = M.groupby(["pid", "season"]).n.transform("sum")
    M = M[tot >= 60].reset_index(drop=True)
    ybar = M.groupby(["pid", "season"]).s.sum() / M.groupby(["pid", "season"]).n.sum()
    true_ceiling = sd_skill / np.sqrt(ybar.var())
    return M, float(true_ceiling)


@pytest.fixture(scope="module")
def planted():
    return [simulate(s) for s in range(4)]


def test_corrected_estimators_recover_the_planted_ceiling(planted):
    errs = {k: [] for k in ("balanced", "cluster")}        # the plan names these two; the jackknife runs about 0.02-0.05 low in small samples
    for M, truth in planted:
        est = S.all_estimates(M, reps=30)
        for k in errs:
            errs[k].append(est[k]["ceiling"] - truth)
    for k, v in errs.items():
        assert abs(np.mean(v)) < 0.03, (k, np.mean(v))


def test_the_published_odd_even_split_is_biased_low(planted):
    d = [S.all_estimates(M, reps=10)["odd_even"]["ceiling"] - truth for M, truth in planted]
    assert np.mean(d) < -0.02                               # the audit's finding, reproduced under a known truth


def test_no_skill_gives_a_zero_ceiling():
    M, truth = simulate(9, sd_skill=0.0)
    est = S.all_estimates(M, reps=10)
    assert est["cluster"]["ceiling"] < 0.25 and est["balanced"]["ceiling"] < 0.25


def test_noise_variance_shrinks_with_more_balls():
    a, _ = simulate(1, sd_ball=1.5); b, _ = simulate(1, sd_ball=3.0)
    assert S.noise_and_mean(b).v.mean() > S.noise_and_mean(a).v.mean()


def test_half_reliability_point():
    assert S.half_reliability_point(0.5, 200) == pytest.approx(200)
    assert S.half_reliability_point(0.25, 100) == pytest.approx(300)


def test_a_player_in_one_match_has_no_noise_estimate():
    M = pd.DataFrame({"pid": [1, 1, 2], "season": 2017, "match_id": ["a", "b", "c"], "s": [1.0, 2.0, 3.0], "n": [40, 40, 80]})
    assert set(S.noise_and_mean(M).pid) == {1}


def test_persistent_within_season_form_makes_the_estimators_too_high():
    """The caveat on the ceiling: form shared by neighbouring matches is counted as signal, so every estimator exceeds the skill-only
    ceiling. Nothing in the data can reveal this, which is why the README says the ceilings are upper bounds."""
    rng = np.random.default_rng(3)
    M, _ = simulate(2)
    M = M.sort_values(["pid", "season", "match_id"]).reset_index(drop=True)
    form = np.zeros(len(M))
    for _, idx in M.groupby(["pid", "season"]).indices.items():
        f = 0.0
        for j in idx:
            f = 0.8 * f + 0.6 * 0.10 * rng.normal()
            form[j] = f
    Mf = M.assign(s=M.s + M.n * form)
    g = Mf.groupby(["pid", "season"])
    skill_only_truth = 0.08 / np.sqrt((g.s.sum() / g.n.sum()).var())                      # the planted skill spread over the observed spread
    for name in ("cluster", "balanced"):
        assert S.all_estimates(Mf, reps=10)[name]["ceiling"] > skill_only_truth + 0.04
