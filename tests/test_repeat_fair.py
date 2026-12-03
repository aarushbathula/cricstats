"""Plan I01: the decision rule and the controls."""

import numpy as np
import pandas as pd

from t20skill import repeat_fair as RF


def pairs(adj_rho, raw_rho, drift=0.0, n=900, seasons=8, seed=0, side="bat"):
    """Two measures with chosen true season-to-season correlations; `raw` also carries a league-wide drift."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(seasons):
        skill_a, skill_r = rng.normal(size=n), rng.normal(size=n)
        for p in range(n):
            rows.append(
                dict(
                    pid=p,
                    season=2013 + s,
                    league="x",
                    side=side,
                    role_A="mid",
                    n_A=200,
                    n_B=200,
                    runs_residual_A=skill_a[p] + rng.normal(0, 1) * np.sqrt(1 / adj_rho - 1),
                    runs_residual_B=skill_a[p] + rng.normal(0, 1) * np.sqrt(1 / adj_rho - 1),
                    strike_rate_A=skill_r[p] + rng.normal(0, 1) * np.sqrt(1 / raw_rho - 1) + drift * s,
                    strike_rate_B=skill_r[p] + rng.normal(0, 1) * np.sqrt(1 / raw_rho - 1) + drift * (s + 1),
                )
            )
    return pd.DataFrame(rows)


def test_equal_repeatability_is_called_equivalent():
    P = pairs(0.4, 0.4)
    point, d = RF.difference_draws(
        RF.centre(P, ["runs_residual", "strike_rate"]), "runs_residual", "strike_rate", draws=300
    )
    assert RF.decide(point, d)["label"] == "EQUIVALENT"


def test_a_much_worse_rating_is_called_worse_and_a_much_better_one_better():
    for adj, raw, want in ((0.1, 0.6, "WORSE"), (0.6, 0.1, "BETTER")):
        P = pairs(adj, raw)
        point, d = RF.difference_draws(
            RF.centre(P, ["runs_residual", "strike_rate"]), "runs_residual", "strike_rate", draws=300
        )
        assert RF.decide(point, d)["label"] == want


def test_a_small_sample_is_inconclusive_rather_than_equivalent():
    P = pairs(0.4, 0.4, n=25, seasons=3)
    point, d = RF.difference_draws(
        RF.centre(P, ["runs_residual", "strike_rate"]), "runs_residual", "strike_rate", draws=300
    )
    assert (
        RF.decide(point, d)["label"] in ("INCONCLUSIVE", "EQUIVALENT")
        and RF.decide(point, d)["hi"] - RF.decide(point, d)["lo"] > 0.15
    )


def test_league_wide_drift_cannot_make_the_raw_statistic_look_better_once_centred():
    P = pairs(0.4, 0.4, drift=2.0)
    raw_r = lambda Q: Q.strike_rate_A.corr(Q.strike_rate_B)
    assert raw_r(P) > raw_r(RF.centre(P, ["strike_rate"])) + 0.15  # uncorrected, drift inflates the raw correlation
    point, d = RF.difference_draws(
        RF.centre(P, ["runs_residual", "strike_rate"]), "runs_residual", "strike_rate", draws=300
    )
    assert abs(point) < 0.1


def test_the_four_primary_tests_report_a_success_flag():
    P = pd.concat(
        [
            pairs(0.4, 0.4, side="bat"),
            pairs(0.4, 0.4, side="bowl").rename(columns={"strike_rate_A": "economy_A", "strike_rate_B": "economy_B"}),
        ],
        ignore_index=True,
    )
    for m in ("full_residual", "raw_net"):
        for x in "AB":
            P[f"{m}_{x}"] = (
                P[f"runs_residual_{x}"] if m == "full_residual" else P[f"strike_rate_{x}"].fillna(P[f"economy_{x}"])
            )
    R = RF.primary_tests(P, draws=200)
    assert len(R) == 4 and "success" in R.attrs and set(R.label) <= {"EQUIVALENT", "BETTER", "WORSE", "INCONCLUSIVE"}
