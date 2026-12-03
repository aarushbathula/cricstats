"""Plan I05: the axes, the rotation control and the trade-off statistic."""

import numpy as np
import pandas as pd

from t20skill import intent as I


def pairs(n=800, seasons=6, sd_ab=0.05, sd_int=0.05, noise=0.05, seed=0):
    """Players have a stable ability and a stable intent; runs part R = (A + I)/2 and wicket part K = (A - I)/2 plus noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(seasons):
        A, Iq = rng.normal(0, sd_ab, n), rng.normal(0, sd_int, n)
        r = {x: (A + Iq) / 2 + rng.normal(0, noise, n) for x in "AB"}
        k = {x: (A - Iq) / 2 + rng.normal(0, noise, n) for x in "AB"}
        d = pd.DataFrame(dict(pid=np.arange(n), season=2013 + s, league="x", side="bat", role_A="mid"))
        for x in "AB":
            d[f"runs_residual_{x}"], d[f"full_residual_{x}"] = r[x], r[x] + k[x]
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def test_the_axes_recover_planted_stable_traits():
    P = I.components(pairs(noise=0.02))
    ra, la, _, _ = I.reliability(P, "ability", draws=60)
    ri, li, _, _ = I.reliability(P, "intent", draws=60)
    assert ra > 0.5 and ri > 0.5


def test_a_pure_noise_world_has_no_reliable_intent():
    P = I.components(pairs(sd_ab=0.0, sd_int=0.0, noise=0.05))
    r, lo, hi, _ = I.reliability(P, "intent", draws=60)
    assert abs(r) < 0.1 and hi < 0.2


def test_rotation_by_45_degrees_gives_the_ability_axis_and_minus_45_the_intent_axis():
    P = I.components(pairs(seed=3))
    a = I.rotated(P, 45)
    i = I.rotated(P, -45)
    assert np.corrcoef(a.axis_A, P.ability_A)[0, 1] > 0.999 and np.corrcoef(i.axis_A, P.intent_A)[0, 1] > 0.999


def test_shuffled_players_have_no_reliability():
    P = I.components(pairs(seed=4))
    rng = np.random.default_rng(0)
    P["intent_B"] = rng.permutation(P.intent_B.values)
    assert abs(I.reliability(P, "intent", draws=40)[0]) < 0.08


def test_conditioning_on_intent_removes_a_tradeoff_that_runs_through_it():
    rng = np.random.default_rng(1)
    n = 3000
    intent = rng.normal(size=n)
    E = pd.DataFrame(
        dict(
            pid=np.arange(n),
            season=2017 + np.arange(n) % 8,
            side="bat",
            runs_fc=intent + rng.normal(size=n) * 0.5,
            y_wk=-intent + rng.normal(size=n),
        )
    )
    hist = pd.DataFrame(
        dict(season=E.season, side="bat", pid=E.pid, intent_lag1=intent / 5, intent_lag2=0.0, intent_lag3=0.0)
    )
    pt, _ = I.tradeoff(E, hist, draws=30)
    assert pt["raw"] < -0.4 and abs(pt["partial"]) < 0.5 * abs(pt["raw"])
