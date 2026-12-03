"""Repeatability: raw statistics must not be credited for league-wide drift."""

import numpy as np
import pandas as pd

from fixtures import build, d, full_innings, inn, match
from t20skill import repeatability as R


def drift_pairs(n=250, seasons=12, seed=0):
    """No player has any skill. Strike rate drifts with the era; the ratings are centred and do not."""
    rng = np.random.default_rng(seed)
    trend = np.linspace(110, 150, seasons + 1)
    rows = []
    for s in range(seasons):
        for p in range(n):
            r = dict(pid=p, season=2008 + s, design="adjacent", side="bat", role_A="mid")
            for c in R.METRICS["bat"] + R.RATING:
                base = (trend[s], trend[s + 1]) if c == "strike_rate" else (0.0, 0.0)
                r[f"{c}_A"], r[f"{c}_B"] = base[0] + rng.normal(0, 8), base[1] + rng.normal(0, 8)
            rows.append(r)
    return pd.DataFrame(rows)


def test_pooled_correlation_credits_drift_and_the_season_aware_one_does_not():
    T = R.table(drift_pairs(), draws=40).set_index(["adjust", "metric"]).r
    assert T["pooled", "strike_rate"] > 0.5  # the old design: era drift looks like skill
    assert abs(T["season", "strike_rate"]) < 0.1  # corrected: nobody has skill, so nobody repeats
    assert abs(T["season", "full_effect"]) < 0.1 and abs(T["pooled", "full_effect"]) < 0.1


def test_compare_gives_adjusted_minus_raw_and_it_is_flat_once_corrected():
    C = R.compare(drift_pairs(), "season", draws=40).set_index("comparison")
    assert abs(C.loc["full_effect-strike_rate", "diff"]) < 0.1
    P = R.compare(drift_pairs(), "pooled", draws=40).set_index("comparison")
    assert P.loc["full_effect-strike_rate", "diff"] < -0.4  # the flawed design makes adjustment look much worse


def test_dismissals_count_run_outs_and_exclude_retirements():
    b, _ = build(
        match(
            [
                inn(
                    "Team A",
                    [
                        d(wk=[("run out", "A2")]),
                        d(wk=[("bowled", "A1")]),
                        d(wk=[("retired hurt", "A3")]),
                        d(wk=[("caught", "A4")]),
                    ],
                ),
                inn("Team B", [d(bat="B1", bowl="A1", non="B2")]),
            ]
        )
    )
    out = R.dismissals(b)
    assert out["a1000002"] == 1 and out["a1000001"] == 1 and out["a1000004"] == 1 and "a1000003" not in out.index
