"""Plan I02: the decision rule on planted signals, and its controls."""

import numpy as np
import pandas as pd

from t20skill import wicketfc as W


def rows(signal_bat, signal_bowl, n=200, seasons=range(2017, 2027), seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for side, k in (("bat", signal_bat), ("bowl", signal_bowl)):
        for s in seasons:
            x = rng.normal(size=n)
            out.append(
                pd.DataFrame(
                    dict(
                        side=side,
                        season=s,
                        pid=np.arange(n),
                        m2=x,
                        m1=0.5 * x + rng.normal(size=n),
                        y_wk=k * x + rng.normal(size=n),
                    )
                )
            )
    return pd.concat(out, ignore_index=True).assign(y_runs=0.0, y_full=0.0)


def test_a_planted_signal_is_supported_and_no_signal_is_not():
    R = W.primary(rows(0.3, 0.0), draws=300, perms=300).set_index("side")
    assert R.loc["bat", "supported"] and not R.loc["bowl", "supported"]
    assert abs(R.loc["bowl", "r_m2"]) < 0.1  # no planted signal: small r, and never "supported"


def test_a_weak_but_significant_signal_is_not_called_supported_when_below_the_margin():
    R = W.primary(rows(0.07, 0.0, n=2500), draws=200, perms=200).set_index("side")
    assert R.loc["bat", "r_m2"] < 0.10 and not R.loc["bat", "supported"]


def test_the_permutation_p_value_is_uniform_under_the_null():
    ps = [
        W.permutation_p(
            rows(0.0, 0.0, n=60, seed=s).query("side == 'bat'").reset_index(drop=True), "m2", draws=100, seed=s
        )
        for s in range(30)
    ]
    assert 0.3 < np.mean(ps) < 0.7 and min(ps) > 0.0


def test_m2_is_kept_over_the_simple_model_only_if_it_gains_enough():
    R = W.primary(rows(0.3, 0.3), draws=300, perms=200)
    assert R.m2_kept_over_m1.all()  # m1 is a noisy copy of m2 here, so m2 is clearly better
