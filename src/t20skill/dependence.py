"""Within an innings, does the outcome of one ball predict the next, once state, skill and balls faced are accounted for?

For each batter-innings (>= 6 balls faced), balls are in the order they faced them. The residual of a ball is
    runs:       xr - (batter effect fitted before the season) - (mean of that by balls already faced)       [H1]
    boundary:   is_boundary - P(boundary | state, balls faced, the batter's boundary rate before the season)       [H2]
    dismissal:  W - P(dismissal | state, balls faced, the batter's dismissal rate before the season)           [H3, see below]
(the two probabilities come from boosted classifiers of the match state, the number of balls already faced and the batter's pre-season
rate, fitted on the analysed balls; a first version of H2 omitted the state and mistook phase clustering for streakiness, see the log)
The statistic is the lag-1 autocorrelation rho = sum(e_t e_{t-1}) / sqrt(sum e_t^2 sum e_{t-1}^2) over consecutive pairs inside
a batter-innings. The null distribution is built by permuting the residuals WITHIN each batter-innings (this keeps the
short-sequence bias that Miller and Sanjurjo describe, so it is in the null). Because a dismissal ends the batter's sequence, a
within-innings shuffle would move dismissals to places they cannot be, so H3 is the regression of the dismissal residual on the
previous ball being a dot, with a cluster-robust (batter-innings) p-value instead of a permutation p-value.
Supported if the permutation p < 0.05 after Holm over the three and |rho| >= 0.006."""

import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier

from . import asof, context, features, varlog
from .config import DERIVED, POOLED, RESULTS, SEED
from .effects import player_effects
from .stats import holm

MIN_BALLS, MDE = 6, 0.006
STATE_COLS = ["is_chase", "over", "ball_in_over", "balls_left", "wkts_before", "need", "rrr", "league_code"]


def pairs(group, e, lag=1):
    """Consecutive pairs inside groups. group must be sorted (contiguous) in play order. Returns (e_t, e_{t-lag}, group of the pair)."""
    group, e = np.asarray(group), np.asarray(e, float)
    ok = group[lag:] == group[:-lag]
    return e[lag:][ok], e[:-lag][ok], group[lag:][ok]


def rho(x, y):
    d = np.sqrt((x**2).sum() * (y**2).sum())
    return float((x * y).sum() / d) if d > 0 else 0.0


def rho_interval(x, y, g):
    """rho and a 95% interval from the spread of the pair products between batter-innings (cluster-robust)."""
    d = np.sqrt((x**2).sum() * (y**2).sum())
    r = (x * y).sum() / d
    code = pd.factorize(g)[0]
    contrib = np.bincount(
        code,
        weights=x * y
        - r * 0.5 * (x**2 * np.sqrt((y**2).sum() / (x**2).sum()) + y**2 * np.sqrt((x**2).sum() / (y**2).sum())),
    )
    se = np.sqrt((contrib**2).sum()) / d
    return float(r), float(r - 1.96 * se), float(r + 1.96 * se)


def permutation_null(group, e, lag=1, draws=999, seed=SEED, dot=None):
    """Distribution of rho when the residuals are shuffled inside each group. Shuffling keeps any level that is common to a whole
    innings, so the null mean is not zero when innings differ; the evidence of ORDER dependence is the excess over that mean.
    dot: if given, the paired series (previous-ball dot indicator, aligned like e) is held fixed (hypothesis H3)."""
    rng = np.random.default_rng(seed)
    group = np.asarray(group)
    e = np.asarray(e, float)
    code = pd.factorize(group)[0]
    ok = group[lag:] == group[:-lag]
    stat = (lambda v: rho(v[lag:][ok], v[:-lag][ok])) if dot is None else (lambda v: rho(v[lag:][ok], dot[:-lag][ok]))
    null = np.array([stat(e[np.lexsort((rng.random(len(e)), code))]) for _ in range(draws)])
    return stat(e), null


def permutation_p(group, e, lag=1, draws=999, seed=SEED, dot=None):
    """Two-sided permutation p of the excess correlation (observed minus the null mean) and the excess itself."""
    real, null = permutation_null(group, e, lag, draws, seed, dot)
    mu = null.mean()
    return (np.sum(np.abs(null - mu) >= abs(real - mu)) + 1) / (draws + 1), float(real - mu)


def build(seasons=range(2017, 2027)):
    """One row per ball faced, 2017-2026, all leagues, with the three residuals and the grouping. Sorted in play order."""
    out = []
    for s in seasons:
        f = context.frame(asof.AsOf(POOLED, s))
        f = f[(f.season == s) & (f.faced == 1)].copy()
        eff = player_effects(POOLED, context.frame(asof.AsOf(POOLED, s - 1)), s - 1)
        f["beff"] = f.batter_pid.map(eff.bat_eff).fillna(0.0)
        f["bowl_eff"] = f.bowler_pid.map(eff.bowl_eff).fillna(
            0.0
        )  # used by a robustness variant: balls in an over share a bowler
        # the batter's boundary rate before the season, centred (as-of history; same definition as the forecasts use)
        h = context.frame(asof.AsOf(POOLED, s - 1))
        h = h[h.season.between(s - 3, s - 1)]
        hist, _ = features.history(h, "bat")
        f["bbnd"] = f.batter_pid.map(hist.bnd).fillna(0.0)
        f["bwk"] = f.batter_pid.map(-hist.wk).fillna(
            0.0
        )  # dismissal rate (history.wk is signed: positive is good for the batter)
        out.append(f)
    d = pd.concat(out, ignore_index=True)
    d = d.sort_values(["league", "match_id", "innings", "batter_pid", "over", "ball_idx"], kind="stable").reset_index(
        drop=True
    )
    d["grp"] = d.league + "|" + d.match_id.astype(str) + "|" + d.innings.astype(str) + "|" + d.batter_pid.astype(str)
    d["bf"] = d.groupby("grp").cumcount()  # balls already faced in this innings
    d = d[d.groupby("grp").bf.transform("size") >= MIN_BALLS].reset_index(drop=True)
    b = d.bf.clip(upper=30)
    d["e_runs"] = d.xr - d.beff
    d["e_runs"] -= d.groupby(b).e_runs.transform("mean")
    d["is_dot"] = (d.runs_bat == 0).astype(float)
    d["dot_c"] = d.is_dot - d.is_dot.mean()
    d["bfc"] = b
    X = d[STATE_COLS + ["bfc"]].astype(float)
    for target, rate, out in (("is_boundary", "bbnd", "e_bnd"), ("W", "bwk", "e_wkt")):
        Z = X.assign(rate=d[rate].values)
        clf = HistGradientBoostingClassifier(
            max_iter=100,
            learning_rate=0.1,
            max_leaf_nodes=24,
            min_samples_leaf=400,
            random_state=0,
            early_stopping=False,
        )
        d[out] = d[target].values - clf.fit(Z, d[target].values).predict_proba(Z)[:, 1]
    return d


def series(d):
    """The three primary statistics: (x, y, group) for the pair of series each one correlates."""
    g = d.grp.values
    x1, y1, g1 = pairs(g, d.e_runs.values)
    x2, y2, g2 = pairs(g, d.e_bnd.values)
    ok = g[1:] == g[:-1]
    x3, y3, g3 = d.e_wkt.values[1:][ok], d.dot_c.values[:-1][ok], g[1:][ok]  # dismissal residual vs previous ball a dot
    return {"runs": (x1, y1, g1), "boundary": (x2, y2, g2), "dismissal_after_dot": (x3, y3, g3)}


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    varlog.reset("dependence")
    # the first, flawed run is part of the record (status failed): H2 omitted the state; H3's permutation null violated the termination constraint
    varlog.log(
        "dependence",
        "first_run|runs",
        "runs residual, first run",
        0.00415,
        status="secondary",
        note="raw rho 0.01638, permutation p 0.001; excess below the 0.006 margin",
    )
    varlog.log(
        "dependence",
        "first_run|boundary",
        "boundary residual WITHOUT state adjustment",
        0.01286,
        status="failed",
        note="raw rho 0.03023; phase clustering mistaken for streakiness; discarded and redone with state",
    )
    varlog.log(
        "dependence",
        "first_run|dismissal_after_dot",
        "H3 with within-innings permutation",
        -0.02502,
        status="failed",
        note="the null moved dismissals to places they cannot be (a dismissal ends the sequence); replaced by a cluster-robust regression",
    )
    context.USE_CACHE = True
    d = build()
    d.to_parquet(DERIVED / "dependence_balls.parquet")
    S = series(d)
    rows = []
    for name, (x, y, g) in S.items():
        r, lo, hi = rho_interval(x, y, g)
        col = {"runs": "e_runs", "boundary": "e_bnd", "dismissal_after_dot": "e_wkt"}[name]
        if name == "dismissal_after_dot":
            from scipy.stats import norm

            excess, p = (
                r,
                float(2 * norm.sf(abs(r / ((hi - lo) / 3.92)))),
            )  # cluster-robust interval -> normal p; no permutation
            rows.append(dict(hypothesis=name, rho=r, excess=excess, lo=lo, hi=hi, p_perm=p, pairs=len(x)))
            print(name, round(r, 5), p, flush=True)
            continue
        p, excess = permutation_p(d.grp.values, d[col].values, 1, 999)
        rows.append(
            dict(
                hypothesis=name,
                rho=r,
                excess=excess,
                lo=lo - (r - excess),
                hi=hi - (r - excess),
                p_perm=p,
                pairs=len(x),
            )
        )
        print(name, round(r, 5), round(excess, 5), p, flush=True)
    R = pd.DataFrame(rows)
    R["p_holm"], _ = holm(R.p_perm.values)
    R["supported"] = (R.p_holm < 0.05) & (R.excess.abs() >= MDE)
    R.round(6).to_csv(RESULTS / "dependence.csv", index=False)
    for _, r in R.iterrows():
        varlog.log(
            "dependence",
            f"primary|{r.hypothesis}",
            f"supported={r.supported}",
            r.excess,
            r.lo,
            r.hi,
            "primary",
            f"raw rho={r.rho:.5f}; permutation p={r.p_perm:.4f}, Holm {r.p_holm:.4f}",
        )
    variants(d)


def variants(d):
    g = d.grp.values
    for lag in (2, 3):
        x, y, gg = pairs(g, d.e_runs.values, lag)
        r, lo, hi = rho_interval(x, y, gg)
        varlog.log("dependence", f"variant|lag {lag}", f"runs residual, lag {lag}", r, lo, hi)
    for label, lo_b, hi_b in (("balls faced 1-6", 1, 6), ("balls faced 7-15", 7, 15), ("balls faced 16+", 16, 999)):
        x, y, gg = pairs(g, d.e_runs.values)
        later = d.bf.values[1:][g[1:] == g[:-1]]
        m = (later >= lo_b) & (later <= hi_b)
        r, a, b = rho_interval(x[m], y[m], gg[m]) if m.sum() > 100 else (np.nan, np.nan, np.nan)
        varlog.log("dependence", f"variant|{label}", f"runs residual, later ball {label}", r, a, b)
    x, y, gg = pairs(g, d.e_runs.values)
    later = d.bf.values[1:][g[1:] == g[:-1]]
    m = later >= 3
    varlog.log(
        "dependence",
        "variant|excluding the first three balls",
        "later ball is at least the fourth",
        *rho_interval(x[m], y[m], gg[m]),
    )
    for lg in sorted(d.league.unique()):
        s = d[d.league == lg]
        x, y, gg = pairs(s.grp.values, s.e_runs.values)
        varlog.log("dependence", f"variant|league {lg}", f"runs residual, {lg}", *rho_interval(x, y, gg))
    for inn in (1, 2):
        s = d[d.innings == inn]
        x, y, gg = pairs(s.grp.values, s.e_runs.values)
        varlog.log("dependence", f"variant|innings {inn}", f"runs residual, innings {inn}", *rho_interval(x, y, gg))
    ok = g[1:] == g[:-1]
    bnd_prev = d.is_boundary.values[:-1][ok] - d.is_boundary.mean()
    e = d.e_runs.values[1:][ok]
    varlog.log(
        "dependence",
        "variant|previous ball a boundary",
        "runs residual vs previous-ball boundary indicator",
        rho(e, bnd_prev),
        status="secondary",
    )
    # a shared bowler can make neighbouring balls look dependent: adjust for them, and split the pairs by whether the over changed
    d = d.assign(e_runs_bowl=d.e_runs + d.bowl_eff)
    x, y, gg = pairs(g, d.e_runs_bowl.values)
    varlog.log(
        "dependence",
        "variant|bowler effect removed",
        "runs residual also adjusted for the as-of bowler effect",
        *rho_interval(x, y, gg),
    )
    same = (
        (d.match_id.values[1:] == d.match_id.values[:-1])
        & (d.innings.values[1:] == d.innings.values[:-1])
        & (d.over.values[1:] == d.over.values[:-1])
    )
    ok = g[1:] == g[:-1]
    for name, e in (("runs", d.e_runs.values), ("boundary", d.e_bnd.values)):
        for label, m in (("same over (same bowler)", same[ok]), ("across an over boundary", ~same[ok])):
            x, y, gg = pairs(g, e)
            varlog.log(
                "dependence",
                f"variant|{name}|{label}",
                f"{name} residual, pairs {label}",
                *rho_interval(x[m], y[m], gg[m]),
            )
    x3, y3 = d.e_wkt.values[1:][ok], d.dot_c.values[:-1][ok]
    for label, m in (("same over (same bowler)", same[ok]), ("across an over boundary", ~same[ok])):
        varlog.log(
            "dependence",
            f"variant|dismissal after dot|{label}",
            f"dismissal residual on previous dot, pairs {label}",
            *rho_interval(x3[m], y3[m], g[1:][ok][m]),
        )
    # controls
    rng = np.random.default_rng(0)
    code = pd.factorize(d.batter_pid)[0]
    sh = d.e_runs.values.copy()
    for b in np.unique(code):  # shuffle across a batter's innings and balls: order destroyed, batter kept
        idx = np.flatnonzero(code == b)
        sh[idx] = sh[rng.permutation(idx)]
    x, y, _ = pairs(g, sh)
    varlog.log(
        "dependence",
        "control|shuffled across a batter's balls",
        "order destroyed, batter kept",
        rho(x, y),
        status="control",
    )
    x, y, _ = pairs(g, rng.permutation(d.e_runs.values))
    varlog.log("dependence", "control|shuffled across batters", "all balls shuffled", rho(x, y), status="control")
    x, y, _ = pairs(g, rng.normal(size=len(d)))
    varlog.log(
        "dependence",
        "control|independent simulated balls",
        "same grouping, independent noise",
        rho(x, y),
        status="control",
    )
