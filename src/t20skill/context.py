"""Context model: what an average player would do from this match state.

    x = (R - E[R]) - V * (W - E[W])

R = runs charged to the bowler, W = bowler-credited wicket, V = runs a wicket costs the batting side from here, taken from
the monotone, target-aware remaining-runs model in runvalue.py. The model never sees player, team, venue or season; those
enter later as effects. Boosted trees, fit on AsOf data. Early stopping is off, so the stated tree counts are the counts."""

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from . import runvalue
from .config import DERIVED

TREES = dict(
    max_iter=150,
    learning_rate=0.08,
    max_leaf_nodes=24,
    min_samples_leaf=400,
    l2_regularization=1.0,
    random_state=0,
    early_stopping=False,
)
USE_CACHE = True  # tests switch this off so that a "clean" and a "scrambled" run cannot share a fit


def _categorical(cols):
    return dict(categorical_features=[cols.index("league_code")]) if "league_code" in cols else {}


def fit(spec, df):
    cols = list(spec.features)
    X = df[cols].astype(float)
    return dict(
        runs=HistGradientBoostingRegressor(**TREES, **_categorical(cols)).fit(X, df["R"].values),
        wicket=HistGradientBoostingClassifier(**TREES, **_categorical(cols)).fit(X, df["W"].values),
        remaining=runvalue.fit_remaining(df, spec.multi_league),
    )


def predict(spec, models, df):
    """Per delivery: x (full residual), xr (runs part) and the expectations behind them."""
    X = df[list(spec.features)].astype(float)
    er, ew = models["runs"].predict(X), models["wicket"].predict_proba(X)[:, 1]
    V = runvalue.wicket_value(models["remaining"], df, spec.multi_league)
    x = (df["R"].values - er) - V * (df["W"].values - ew)
    f = lambda a: np.asarray(a, dtype=np.float32)
    return pd.DataFrame({"x": f(x), "er": f(er), "ew": f(ew), "V": f(V)}, index=df.index)


def code_hash():
    """Hash of the source that defines the fit, and of the libraries it runs on."""
    h = hashlib.sha256()
    for mod in (sys.modules[__name__], runvalue):
        h.update(Path(mod.__file__).read_bytes())
    h.update(repr((sklearn.__version__, np.__version__, pd.__version__, sys.version_info[:3])).encode())
    return h.hexdigest()


def digest(spec, df):
    """Changes whenever the data the fit would see, the specification, the code or the libraries change."""
    cols = sorted(
        set(spec.features)
        | {
            "R",
            "W",
            "rem_runs",
            "legal",
            "season",
            "need",
            "is_chase",
            "balls_left",
            "wkts_before",
            "runs_before",
            "bat_won",
            "fit_ok",
        }
        | ({"league_code"} if spec.multi_league else set())
    )
    h = hashlib.sha256(repr((spec, TREES, len(df), code_hash())).encode())
    h.update(pd.util.hash_pandas_object(df[cols], index=True).values.tobytes())
    return h.hexdigest()[:16]


def residuals(asof, cache=None):
    """Residuals for every delivery in the window, from a model fit on that window. Cached under a digest of the inputs
    and the code, so refreshed data or changed code can never be paired with an old fit."""
    cache = DERIVED / "context" if cache is None else cache
    p = cache / f"{asof.spec.name}_{asof.k}_{digest(asof.spec, asof.df)}.parquet"
    if USE_CACHE and p.exists():
        return pd.read_parquet(p)
    r = predict(asof.spec, fit(asof.spec, asof.df), asof.df)
    if USE_CACHE:
        cache.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".{os.getpid()}.tmp")
        r.to_parquet(tmp)
        os.replace(tmp, p)
    return r


def frame(asof, cache=None):
    """The as-of deliveries with x and xr = R - E[R] attached."""
    r = residuals(asof, cache)
    return asof.df.assign(x=r.x, xr=asof.df.R.values - r.er.values, V=r.V.values, ew=r.ew.values)
