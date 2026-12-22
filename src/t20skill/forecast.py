"""Forecast each IPL player's next-season per-ball quality, and score it.

Rows: player-seasons with >= 60 deliveries in the target season. Predictors: dated before that season's cutoff.
Every model for season s is fit on seasons < s. Predictors and targets are demeaned within side x season.
Targets: y_full, the residual with its wicket term; y_runs, the runs part only (chosen as headline after looking);
y_wk = y_full - y_runs, the wicket component."""

import itertools

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from . import asof, context, features, reliability, state_space
from .config import (
    DERIVED,
    DRAWS,
    EVAL_FROM,
    FORECAST_SEASONS,
    MIN_TARGET_DELIVERIES,
    NEWCOMER_DELIVERIES,
    POOLED,
    RESULTS,
    SPLIT,
)
from .effects import player_effects
from . import varlog
from .stats import bootstrap, bootstrap_two_way, demean, interval

RATE = ["runs_ipl", "runs_all", "bnd_all", "dot_all", "wk_all"]
SIZE = ["log_prior_ipl", "log_prior_other", "log_recent"]
BASE = ["effect_pooled", "effect_split"] + RATE + SIZE
GRANULAR = [
    "ph0_xr",
    "ph1_xr",
    "ph2_xr",
    "ph0_share",
    "ph2_share",
    "form_season",
    "form_10_matches",
    "form_ipl_season",
    "career",
    "bnd",
    "dot",
    "wk",
    "pos_mean",
    "pos_top",
    "log_recent_weighted",
]
DRIFT = ["ss_mean", "ss_sd"]
TARGETS = ["y_runs", "y_wk", "y_full"]
BLEND = [c for c in BASE if c != "log_recent"]
SETS = {"base": BASE, "base+granular": BASE + GRANULAR, "base+granular+drift": BASE + GRANULAR + DRIFT}
GRID = {
    "ols": [None],
    "ridge": [dict(alpha=a) for a in (0.3, 3, 30, 300, 3000)],
    "forest": [dict(min_samples_leaf=m, max_features=f) for m, f in itertools.product((10, 30, 80), (0.3, 0.6))],
    "boosting": [
        dict(max_iter=i, max_depth=d, min_samples_leaf=m)
        for i, d, m in itertools.product((100, 300, 700), (2, 3), (20, 60))
    ],
}


# ---- dataset ---------------------------------------------------------------------------------------------------------


def visible(k, extras=True):
    """Everything the predictors for season k+1 may see, each part read through AsOf."""
    pooled = context.frame(asof.AsOf(POOLED, k))
    count = lambda d: pd.concat([d.batter_pid, d.bowler_pid]).value_counts()
    h_all = pooled[pooled.season.between(k - 2, k)]  # every history read goes through AsOf
    return dict(
        k=k,
        effect={
            "effect_split": player_effects(SPLIT, context.frame(asof.AsOf(SPLIT, k)), k),
            "effect_pooled": player_effects(POOLED, pooled, k),
        },
        prior={
            "log_prior_ipl": count(pooled[pooled.league == "ipl"]),
            "log_prior_other": count(pooled[pooled.league != "ipl"]),
        },
        h_all=h_all,
        h_ipl=h_all[h_all.league == "ipl"],
        d=features.demeaned(pooled) if extras else None,
    )


def predictors(v, side, players, shrunk=True, extras=True, centre=True):
    """One row of predictors per player in `players`, from visible(k); and the fitted drift parameters (None without extras).
    A player's row does not depend on who else is asked for, so a forecast can be made before the squads are known."""
    fa, na = features.history(v["h_all"], side, shrunk, centre)
    fi, _ = features.history(v["h_ipl"], side, shrunk, centre)
    X, fitted = pd.DataFrame(index=players), None
    for c in fa:
        X[f"{c}_all"] = fa[c].reindex(players).fillna(fa[c].mean())
    X["runs_ipl"] = fi.runs.reindex(players).fillna(fi.runs.mean())
    for c, e in v["effect"].items():
        X[c] = e[f"{side}_eff"].reindex(players).fillna(0)
    for c, n in {**v["prior"], "log_recent": na}.items():
        X[c] = np.log1p(n.reindex(players).fillna(0))
    if extras:
        G = features.granular(v["d"], v["k"], side)
        X = X.join(G).fillna(G.mean())  # the as-of population mean, never the selected players' mean
        ss, fitted = state_space.forecast(v["d"], side)
        X = X.join(ss)
        X["ss_mean"] = X.ss_mean.fillna(0.0)  # an unseen player: the prior mean
        X["ss_sd"] = X.ss_sd.fillna(np.sqrt(fitted["tau"] ** 2 + fitted["q"]))
    return X, fitted


def build(seasons=FORECAST_SEASONS, shrunk=True, extras=True, centre=True):
    """One row per player-season and side, undemeaned; the halves of each target season for the noise ceiling; and the
    fitted drift parameters."""
    rows, halves, drift = [], [], []
    for s in seasons:
        t = context.frame(asof.AsOf(SPLIT, s))
        t = t[t.season == s]
        v = visible(s - 1, extras)
        for side in ("bat", "bowl"):
            T = features.targets(t, side)
            T = T[T.n >= MIN_TARGET_DELIVERIES]
            X, fitted = predictors(v, side, T.index, shrunk, extras, centre)
            if extras:
                drift.append(dict(season=s, side=side, **fitted))
            rows.append(T.join(X).assign(side=side, season=s).rename_axis("pid").reset_index())
            halves.append(reliability.halves(t, side, T.index).assign(side=side, season=s))
        print("features", s, flush=True)
    D = pd.concat(rows, ignore_index=True)
    D["group"] = np.where(D.log_prior_ipl >= np.log1p(NEWCOMER_DELIVERIES), "established", "newcomer")
    return D, pd.concat(halves, ignore_index=True), pd.DataFrame(drift)


def prepare(D):
    """Targets are centred within side x season (so scoring-era shifts earn no credit); predictors were centred as of the cutoff
    in build() and are not touched, so nothing here depends on who played, or on any other season. A missing value is 0."""
    D = D.copy()
    for c in GRANULAR + DRIFT:
        if c not in D:
            D[c] = np.nan
        D[c] = D[c].fillna(0.0)
    return demean(D, TARGETS)


# ---- models ----------------------------------------------------------------------------------------------------------


def make(name, p):
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(**p))
    if name == "forest":
        return RandomForestRegressor(n_estimators=400, n_jobs=1, random_state=0, **p)
    return HistGradientBoostingRegressor(learning_rate=0.03, l2_regularization=1.0, random_state=0, **p)


def fit_predict(name, p, train, test, cols, target):
    if name == "ols":
        A = lambda f: np.c_[np.ones(len(f)), f[cols].values]
        return A(test) @ np.linalg.lstsq(A(train), train[target].values, rcond=None)[0]
    with threadpool_limits(1, user_api="openmp"):  # a few hundred rows: threads cost more than they save
        return make(name, p).fit(train[cols].values, train[target].values).predict(test[cols].values)


def skill(prediction, outcome):
    """Correlation, or 0 for a constant prediction, whose correlation is undefined and numerically just rounding noise."""
    return 0.0 if np.std(prediction) < 1e-9 else np.corrcoef(prediction, outcome)[0, 1]


def chained(D, name, cols, target="y_runs"):
    """Forward-chained predictions with a nested search: each setting is scored on seasons s-2 and s-1, each from a fit
    on earlier seasons only; the winner is refit on all seasons < s. Season s is never seen by the search."""
    out, chosen = pd.Series(np.nan, index=D.index), []
    for side, g in D.groupby("side"):
        for s in sorted(x for x in g.season.unique() if x >= EVAL_FROM):
            train, test = g[g.season < s], g[g.season == s]
            p = GRID[name][0]
            if len(GRID[name]) > 1:
                folds = [(train[train.season < v], train[train.season == v]) for v in (s - 2, s - 1)]
                score = [
                    np.mean([skill(fit_predict(name, q, tr, va, cols, target), va[target]) for tr, va in folds])
                    for q in GRID[name]
                ]
                p = GRID[name][int(np.argmax(score))]
            chosen.append(dict(side=side, season=s, model=name, setting=str(p)))
            out[test.index] = fit_predict(name, p, train, test, cols, target)
    return out, pd.DataFrame(chosen)


# ---- scoring ---------------------------------------------------------------------------------------------------------


def score(E, predictors, target, reference):
    """r with the target for each predictor; two-way (player x season) 95% interval, the player-only interval beside it; the paired
    difference from `reference` (two-way); and out-of-sample R2 (for predictors on the target's scale)."""
    out = []
    for (side, group), g in pd.concat([E, E.assign(group="all")]).groupby(["side", "group"]):
        corr = lambda f: {c: f[c].corr(f[target]) for c in predictors}
        cols = ["pid", "season", target] + predictors
        base = corr(g)
        b, bp = (
            bootstrap_two_way(g[cols], corr, draws=DRAWS),
            bootstrap(g[["pid", target] + predictors], corr, draws=DRAWS // 2),
        )
        lo, hi = interval(b)
        plo, phi = interval(bp)
        dlo, dhi = interval(b.sub(b[reference], axis=0))
        for c in predictors:
            out.append(
                dict(
                    target=target,
                    side=side,
                    group=group,
                    n=len(g),
                    players=g.pid.nunique(),
                    predictor=c,
                    r=base[c],
                    lo=lo[c],
                    hi=hi[c],
                    lo_player=plo[c],
                    hi_player=phi[c],
                    minus_reference=base[c] - base[reference],
                    diff_lo=dlo[c],
                    diff_hi=dhi[c],
                    reference=reference,
                    R2=1 - ((g[target] - g[c]) ** 2).sum() / (g[target] ** 2).sum()
                    if "|" in c or c == "linear_blend"
                    else np.nan,
                )
            )
    return pd.DataFrame(out)


SINGLE = ["runs_ipl", "runs_all", "effect_split", "effect_pooled", "ss_mean"]


def main():
    D, H, drift = build()
    D = prepare(D)
    settings, tables = [], []
    for target in TARGETS:
        D["linear_blend"] = D[f"linear_blend_{target}"] = chained(D, "ols", BLEND, target)[0]
        stacks = []
        if target == "y_runs":  # the search was only ever run on the runs target
            for (sname, cols), name in itertools.product(SETS.items(), GRID):
                c = f"{name} | {sname}"
                D[c], ch = chained(D, name, cols)
                stacks.append(c)
                settings.append(ch.assign(features=sname))
                print("fitted", c, flush=True)
        E = D[D.season >= EVAL_FROM]
        tables.append(score(E, SINGLE + ["linear_blend"] + stacks, target, "linear_blend"))
    RESULTS.mkdir(parents=True, exist_ok=True)
    R = pd.concat(tables)
    R.round(4).to_csv(RESULTS / "forecast.csv", index=False)
    varlog.reset("forecast")
    for _, r in R[R.group == "all"].iterrows():  # every model scored is a variant: the log is the denominator
        varlog.log(
            "forecast",
            f"{r.target}|{r.side}|{r.predictor}",
            "forecast correlation, all players",
            r.r,
            r.lo,
            r.hi,
            "secondary" if r.predictor in SINGLE + ["linear_blend"] else "secondary",
            "one of the twelve stacks" if "|" in r.predictor else "",
        )
    pd.concat(settings).to_csv(RESULTS / "forecast_search.csv", index=False)
    drift.to_csv(RESULTS / "drift_parameters.csv", index=False)
    D = D.drop(columns="linear_blend")
    E = D[D.season >= EVAL_FROM]
    by = pd.DataFrame(
        [
            dict(
                side=sd,
                season=s,
                n=len(g),
                **{c: g[c].corr(g.y_runs) for c in ("runs_all", "effect_pooled", "ss_mean")},
            )
            for (sd, s), g in E.groupby(["side", "season"])
        ]
    )
    by.round(4).to_csv(RESULTS / "forecast_by_season.csv", index=False)
    C = reliability.ceiling(H[H.season >= EVAL_FROM])
    C.round(4).to_csv(
        RESULTS / "noise_ceiling_published_estimator.csv", index=False
    )  # the odd/even estimator, for the before/after; stabilisation.py writes noise_ceiling.csv
    DERIVED.mkdir(exist_ok=True, parents=True)
    E.to_parquet(DERIVED / "forecast_rows.parquet")
    print(
        R[R.group == "all"].pivot_table(index="predictor", columns=["target", "side"], values="r").round(3).to_string()
    )
    print(C.round(3).to_string(index=False))
