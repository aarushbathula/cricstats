"""The baseline's mechanics and its leak controls."""

import numpy as np
import pandas as pd
import pytest

from t20skill import marcel as Mc


def history(rows):
    """rows: (tgt, pid, lag, balls, mean) -> the long table the forecast reads."""
    return pd.DataFrame([dict(tgt=t, side="bat", pid=p, j=t - l, lag=l, w=w, xr=w * m) for t, p, l, w, m in rows])


def test_infinite_ballast_gives_the_mean_and_no_ballast_gives_the_weighted_average():
    H = history([(2020, 1, 1, 100, 0.2), (2020, 1, 2, 100, 0.0), (2020, 1, 3, 100, -0.1)])
    f0 = Mc.forecast_rows(H, Mc.WEIGHTS["5/4/3"], 0.0)
    assert f0.iloc[0] == pytest.approx((5 * 20 + 4 * 0 + 3 * -10) / (12 * 100))
    assert abs(Mc.forecast_rows(H, Mc.WEIGHTS["5/4/3"], 1e12).iloc[0]) < 1e-9


def test_recent_seasons_count_more_and_few_balls_are_pulled_to_zero():
    H = history([(2020, 1, 1, 100, 0.3), (2020, 1, 3, 100, -0.3), (2020, 2, 1, 5, 0.3), (2020, 3, 1, 500, 0.3)])
    f = Mc.forecast_rows(H, Mc.WEIGHTS["5/4/3"], 200).droplevel([0, 1])
    assert f[1] > 0  # lag 1 outweighs lag 3
    assert f[3] > f[2] > 0  # same rate, more balls, less shrinkage


def fake(seed=0, n=120, seasons=range(2014, 2022)):
    """Players with a stable skill: history and target both depend on it."""
    rng = np.random.default_rng(seed)
    skill = rng.normal(0, 0.08, n)
    hist, tg = [], []
    for s in seasons:
        for p in range(n):
            tg.append(dict(side="bat", season=s, pid=p, y_runs=skill[p] + rng.normal(0, 0.08), y_wk=0.0, y_full=0.0))
            for lag in (1, 2, 3, 4):
                w = 120.0
                hist.append(
                    dict(
                        tgt=s,
                        side="bat",
                        pid=p,
                        j=s - lag,
                        lag=lag,
                        w=w,
                        xr=w * (skill[p] + rng.normal(0, 0.1)),
                        wk=0.0,
                        x=0.0,
                    )
                )
    return pd.DataFrame(tg), pd.DataFrame(hist)


def test_it_forecasts_a_stable_skill_and_a_shuffled_forecast_does_not():
    D, H = fake()
    pred, _ = Mc.marcel(D, H)
    ok = D.season >= 2017
    assert D.y_runs[ok].corr(pred[ok]) > 0.25
    shuffled = pred.groupby([D.side, D.season]).transform(lambda s: np.random.default_rng(1).permutation(s.values))
    assert abs(D.y_runs[ok].corr(shuffled[ok])) < 0.12


def test_the_ballast_is_chosen_without_looking_at_the_scored_season():
    D, H = fake()
    _, c1 = Mc.marcel(D, H)
    D2 = D.copy()
    m = D2.season == 2019
    D2.loc[m, "y_runs"] = np.random.default_rng(3).normal(0, 1, m.sum())
    _, c2 = Mc.marcel(D2, H)
    assert c1[("bat", 2019)] == c2[("bat", 2019)]  # season 2019's own outcomes do not choose its N0
    # that later choices do move is checked in test_mut_leak.py


def test_league_offsets_recover_a_planted_gap_between_leagues_from_movers_only():
    rng = np.random.default_rng(0)
    skill = rng.normal(0, 0.1, 300)
    rows = []
    for p in range(300):
        rows.append(dict(pid=p, league="ipl", w=200.0, xr=skill[p] + rng.normal(0, 0.05)))
        if p < 120:  # only some players also play in the other league, where everyone looks 0.1 worse
            rows.append(dict(pid=p, league="bbl", w=200.0, xr=skill[p] - 0.10 + rng.normal(0, 0.05)))
        else:
            rows.append(dict(pid=p + 1000, league="bbl", w=200.0, xr=rng.normal(-0.10, 0.1)))
    d = pd.DataFrame(rows)
    out = Mc.league_offsets(d, "xr", "pid")
    assert out["ipl"] == 0.0 and out["bbl"] == pytest.approx(-0.10, abs=0.02)


def test_newcomer_comparison_uses_standard_marcel_not_ipl_only(monkeypatch):
    """The 'league offsets, newcomers only' variant must compare against the standard forecast."""
    rng = np.random.default_rng(0)
    n = 40
    D = pd.DataFrame(dict(side=["bat"] * n, season=2024, pid=range(n), y_runs=rng.normal(size=n)))
    E = D.assign(group="newcomer")
    standard, ipl_only, translated = (pd.Series(rng.normal(size=n)) for _ in range(3))
    ipl_H = object()

    def fake_marcel(D_, H, weights=None, target="y_runs", n0=None, comp=None):
        return (ipl_only if H is ipl_H else standard), None

    monkeypatch.setattr(Mc, "marcel", fake_marcel)
    monkeypatch.setattr(Mc, "marcel_component", lambda *a: (translated, None))
    monkeypatch.setattr(Mc, "history_sums", lambda **k: ipl_H)
    monkeypatch.setattr(Mc, "_log_variant", lambda *a, **k: None)
    logged = {}
    monkeypatch.setattr(Mc.varlog, "log", lambda analysis, variant, desc, est=None, **k: logged.setdefault(variant, est))

    Mc.variants(D, object(), E)
    expected = translated.corr(D.y_runs) - standard.corr(D.y_runs)
    assert logged["variant|bat|league offsets, newcomers only"] == pytest.approx(expected)
