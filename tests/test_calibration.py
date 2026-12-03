"""Plan I19: calibration measures, on data where the truth is known."""

import numpy as np
import pandas as pd
import pytest

from t20skill import calibration as C
from t20skill import persistence as P


def synthetic(scale=1.0, n=3000, seed=0):
    """Forecasts with predictive sd s; outcomes drawn with sd = scale * s."""
    rng = np.random.default_rng(seed)
    mu, sd = rng.normal(0, 0.05, n), rng.uniform(0.08, 0.2, n)
    y = mu + scale * sd * rng.normal(size=n)
    return pd.DataFrame(
        dict(
            side="bat", season=2018 + np.arange(n) % 8, pid=np.arange(n), y_runs=y, mu=mu, sd=sd, z=(y - mu) / sd, n=100
        )
    )


def test_gaussian_coverage_matches_the_nominal_level_when_the_model_is_right():
    M = synthetic(1.0)
    for l in C.LEVELS:
        assert C.coverage(M.z, l) == pytest.approx(l, abs=0.03)


def test_understated_noise_undercovers_by_the_amount_theory_predicts():
    M = synthetic(1.3)
    assert C.coverage(M.z, 0.8) == pytest.approx(0.676, abs=0.03)  # 2 Phi(1.2816 / 1.3) - 1


def test_log_score_and_crps_prefer_the_calibrated_forecast():
    M = synthetic(1.3)
    wide = C.log_score(M.y_runs, M.mu, M.sd * 1.3).mean()
    narrow = C.log_score(M.y_runs, M.mu, M.sd).mean()
    assert wide > narrow
    assert C.crps_gaussian(M.y_runs, M.mu, M.sd * 1.3).mean() < C.crps_gaussian(M.y_runs, M.mu, M.sd).mean()


def test_the_walk_forward_scale_uses_only_earlier_seasons():
    M = synthetic(1.3)
    k1 = C.recalibrated(M)
    M2 = M.copy()
    M2.loc[M2.season == 2022, "z"] = 100.0  # wreck one season's errors
    k2 = C.recalibrated(M2)
    assert np.allclose(
        k1[M.season <= 2022], k2[M.season <= 2022]
    )  # that season and earlier seasons' factors do not move
    assert (k1[M.season >= 2020].mean() > 1.2) and abs(k1[M.season >= 2020].mean() - 1.3) < 0.1


def test_permuted_forecasts_undercover_badly():
    M = synthetic(1.0)
    rng = np.random.default_rng(1)
    zp = (M.y_runs - rng.permutation(M.mu.values)) / M.sd
    assert C.coverage(zp, 0.8) < C.coverage(M.z, 0.8) - 0.02


def test_rank_intervals_are_wide_when_levels_are_uncertain():
    rng = np.random.default_rng(0)
    F = pd.DataFrame(dict(k=2025, side="bat", pid=np.arange(200), mean=rng.normal(0, 0.03, 200), level_var=0.05**2))
    th = F["mean"].values[None, :] + rng.normal(size=(500, 200)) * 0.05
    rk = (-th).argsort(1).argsort(1) + 1
    lo, hi = np.percentile(rk, [2.5, 97.5], axis=0)
    assert (hi - lo).mean() > 60  # with noise larger than the spread, ranks are barely identified
