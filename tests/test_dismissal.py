"""PLAN_I06 estimator and controls on simulated Poisson data with planted truth."""

import numpy as np
import pandas as pd

from t20skill import dismissal as ds


def sim(n=400, cv_c=0.3, cv_s=0.3, seed=0, shared=False):
    rng = np.random.default_rng(seed)
    E_c = rng.uniform(5, 40, n)
    E_s = rng.uniform(10, 70, n)
    g = lambda cv: rng.gamma(1 / cv**2, cv**2, n) if cv > 0 else np.ones(n)
    tc = g(cv_c)
    ts = tc if shared else g(cv_s)
    return pd.DataFrame(dict(pid=np.arange(n), Ec=E_c, Es=E_s, Oc=rng.poisson(E_c * tc), Os=rng.poisson(E_s * ts)))


def test_estimator_recovers_planted_cv():
    for cv in (0.0, 0.2, 0.4):
        est = np.mean([ds.cv_mixture(f.Oc, f.Ec) for f in (sim(1500, cv, cv, seed=s) for s in range(5))])
        assert abs(est - cv) < 0.05, (cv, est)


def test_equal_cv_gives_zero_difference_and_rarely_declares():
    diffs = [ds._h1_stat(sim(500, 0.3, 0.3, seed=s))["diff"] for s in range(30)]
    assert abs(np.mean(diffs)) < 0.03
    mean_diff, size = ds.simulate_size(sim(300), sims=40, draws=100)
    assert abs(mean_diff) < 0.05 and size <= 0.1


def test_planted_gap_is_detected():
    f = sim(500, 0.45, 0.15, seed=3)
    est, lo, hi, p, p0, _ = ds.h1(f, draws=200)
    assert 0.2 < est["diff"] < 0.4 and lo > 0.05 and p0 < 0.05


def test_negative_control_common_effect_gives_no_gap():
    """Bowler effect shared by both kinds (type carries no extra skill): CV difference near 0."""
    diffs = [ds._h1_stat(sim(500, 0.3, 0.3, seed=s, shared=True))["diff"] for s in range(20)]
    assert abs(np.mean(diffs)) < 0.03


def test_permutation_preserves_stratum_counts_and_moves_labels():
    rng = np.random.default_rng(1)
    stratum = rng.integers(0, 5, 400)
    label = rng.random(400) < 0.3
    new = ds.permute_within_strata(stratum, label, rng)
    for s in range(5):
        assert new[stratum == s].sum() == label[stratum == s].sum()
    assert (new != label).any()


def test_permutation_null_is_centred_on_zero_when_type_is_unrelated_to_bowler():
    """Events labelled c/s with a shared bowler effect on the total: the within-stratum shuffle keeps the CV difference near 0
    and the observed CV difference of a planted-gap sample lies far above its own null."""
    rng = np.random.default_rng(2)
    nb, lev = 400, 3
    pid = np.repeat(np.arange(nb), 120)
    theta = rng.gamma(1 / 0.3**2, 0.3**2, nb)
    legal = pd.DataFrame(
        dict(
            bowler_pid=pid,
            league="x",
            season=np.tile(np.arange(lev), nb * 120 // lev),
            legal=1,
            faced=1,
            W=0,
            out_kind=None,
            out_pid=None,
            batter_pid="b",
        )
    )
    ev = rng.random(len(legal)) < 0.05 * theta[pid]
    kind = np.where(rng.random(len(legal)) < 0.35, "bowled", "caught")
    legal.loc[ev, "W"] = 1
    legal.loc[ev, "out_kind"] = kind[ev]
    tab = ds.bowler_table(legal, min_balls=100)
    null = ds.permutation_null(legal, tab, draws=150)
    assert abs(null.mean()) < 0.03 and abs(ds._h1_stat(tab)["diff"] - null.mean()) < 3 * null.std()

    # planted gap: bowlers differ in bowled share only
    share = np.clip(rng.normal(0.35, 0.2, nb), 0.02, 0.95)
    kind2 = np.where(rng.random(len(legal)) < share[pid], "bowled", "caught")
    legal.loc[ev, "out_kind"] = kind2[ev]
    tab2 = ds.bowler_table(legal, min_balls=100)
    null2 = ds.permutation_null(legal, tab2, draws=100)
    assert (ds._h1_stat(tab2)["diff"] - null2.mean()) > 3 * null2.std()


def test_kind_definitions():
    d = pd.DataFrame(
        dict(
            W=[1, 1, 1, 1, 1, 0],
            out_kind=["bowled", "lbw", "caught", "caught and bowled", "stumped", "run out"],
            out_pid=["x"] * 6,
            batter_pid=["x"] * 6,
        )
    )
    assert list(ds.kind_flags(d).cls) == ["c", "c", "s", "", "", ""]
    assert list(ds.kind_flags(d, cnb_in_control=True).cls) == ["c", "c", "s", "c", "", ""]


def test_forecast_panel_uses_only_prior_seasons_and_negative_control():
    rng = np.random.default_rng(4)
    rows = []
    for p in range(150):
        skill = rng.gamma(10, 0.1)
        for s in range(2013, 2027):
            n = 100
            rows.append(dict(bowler_pid=p, season=s, legal=n, W=0, out_kind=None, n=n, skill=skill))
    d = pd.DataFrame(rows)
    wk = []
    for _, r in d.iterrows():
        k = rng.poisson(5 * r.skill * 0.1)
        wk += [
            dict(bowler_pid=r.bowler_pid, season=r.season, legal=0, W=1, out_kind=rng.choice(["bowled", "caught"]))
            for _ in range(k)
        ]
    d = pd.concat([d[["bowler_pid", "season", "legal", "W", "out_kind"]], pd.DataFrame(wk)], ignore_index=True)
    panel = ds.forecast_panel(d)
    assert panel.season.min() == 2017 and abs(panel.groupby("season").y.mean()).max() < 1e-12
    # shuffling the target within season destroys both predictors' correlation (negative control)
    p2 = panel.copy()
    p2["y"] = p2.groupby("season").y.transform(lambda x: rng.permutation(x.values))
    assert abs(ds._h2_stat(p2)["ra"]) < 0.12 and abs(ds._h2_stat(p2)["rb"]) < 0.12
    # a future change in season s must not move season-s predictors: drop season 2020 wickets of bowler 0 and compare
    d2 = d[~((d.bowler_pid == 0) & (d.season == 2020) & (d.W == 1))]
    q = ds.forecast_panel(d2)
    a = panel[(panel.pid == 0) & (panel.season == 2020)].a.values
    b = q[(q.pid == 0) & (q.season == 2020)].a.values
    assert np.allclose(a, b, atol=1e-12) and len(a) == 1
