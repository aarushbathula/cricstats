"""Planted-truth tests for toss.py (PLAN_I08): simulated matches with a known venue SD and a known decision rule."""

import numpy as np
import pandas as pd
from scipy import integrate
from scipy.special import expit

from t20skill import toss


def sim(nv=40, ns=8, per=3, sd=0.5, follow=0.0, seed=0, leagues=("ipl", "bbl")):
    """nv venues (split over leagues), ns seasons, `per` matches per venue-season. Decisions: field ~ expit(follow * true venue effect)."""
    rng = np.random.default_rng(seed)
    u = rng.normal(0, sd, nv)
    rows = []
    for v in range(nv):
        lg = leagues[v % len(leagues)]
        for s in range(2010, 2010 + ns):
            for _ in range(per):
                pc = expit(0.2 * (lg == "ipl") + u[v])
                rows.append(
                    dict(
                        league=lg,
                        season=s,
                        venue_c=f"v{v:03d}",
                        chase_win=float(rng.random() < pc),
                        field=float(rng.random() < expit(follow * u[v] + 0.5)),
                    )
                )
    d = pd.DataFrame(rows)
    d["toss_win"] = (rng.random(len(d)) < 0.5).astype(float)
    d["date"] = pd.to_datetime(d.season.astype(str) + "-01-01") + pd.to_timedelta(np.arange(len(d)) % 300, "D")
    d["match_id"] = np.arange(len(d)).astype(str)
    return d.sort_values(["league", "date", "match_id"]).reset_index(drop=True)


def test_quadrature_matches_brute_force_integral():
    rng = np.random.default_rng(1)
    vidx = np.repeat([0, 1, 2], [4, 3, 5])
    y = (rng.random(12) < 0.5).astype(float)
    X = np.ones((12, 1))
    beta, sigma = np.array([0.3]), 0.7
    brute = 0.0
    for v in range(3):
        yy = y[vidx == v]
        f = lambda u: (
            np.prod(np.where(yy == 1, expit(0.3 + u), 1 - expit(0.3 + u)))
            * np.exp(-(u**2) / (2 * sigma**2))
            / (sigma * np.sqrt(2 * np.pi))
        )
        brute += np.log(integrate.quad(f, -12, 12)[0])
    assert abs(toss.marginal_ll(beta, sigma, X, y, vidx, 3) - brute) < 1e-8
    assert toss.QUAD_NODES >= 20


def test_planted_venue_sd_recovered():
    d = sim(nv=60, ns=8, per=4, sd=0.5, seed=2)
    fit, _ = toss.fit_frame(d)
    assert 0.35 < fit["sigma"] < 0.70
    assert toss.lrt_p(fit["ll"], fit["ll0"]) < 0.01


def test_null_sd_small_and_lrt_size():
    rej, sig = [], []
    for k in range(80):
        fit, _ = toss.fit_frame(sim(nv=20, ns=4, per=3, sd=0.0, seed=100 + k))
        sig.append(fit["sigma"])
        rej.append(toss.lrt_p(fit["ll"], fit["ll0"]) < 0.05)
    assert np.mean(sig) < 0.15
    assert 0.0 <= np.mean(rej) <= 0.13


def test_loso_never_uses_own_season():
    d = sim(nv=16, ns=5, per=3, sd=0.5, seed=3)
    a, p, p0 = toss.loso(d)
    e = d.copy()
    own = e.season == 2012
    e.loc[own, "chase_win"] = 1 - e.loc[own, "chase_win"]  # flip every outcome of season 2012
    a2, p2, p02 = toss.loso(e)
    m = own.to_numpy()
    assert np.array_equal(a[m], a2[m]) and np.array_equal(p[m], p2[m]) and np.array_equal(p0[m], p02[m])
    assert not np.allclose(a[~m], a2[~m])  # other seasons do use it


def test_h2_slope_recovered_when_decisions_follow_advantage_and_zero_when_random():
    d = sim(nv=60, ns=8, per=4, sd=0.5, follow=4.0, seed=4)
    r = toss.analyse(d, 1, draws=200)
    assert r["slope"] > 1.0 and r["slope_lo"] > 0 and r["slope_p"] < 0.05
    assert r["gain"] > 0
    d0 = sim(nv=60, ns=8, per=4, sd=0.5, follow=0.0, seed=4)
    r0 = toss.analyse(d0, 1, draws=200)
    assert abs(r0["slope"]) < 0.8 and r0["slope_lo"] < 0 < r0["slope_hi"]


def test_permuted_venue_labels_give_the_null():
    d = sim(nv=60, ns=8, per=4, sd=0.6, seed=5)
    sig, pv = toss.permuted_null(d, 1, reps=10)
    assert toss.fit_frame(d)[0]["sigma"] > 0.4
    assert sig.mean() < 0.2 and np.mean(pv < 0.05) <= 0.3
