"""Plan I02: is the wicket component forecastable?

Target y_wk = y_full - y_runs, the season mean per delivery of the wicket term, signed so that positive is good for the player.
Models: M0 a constant; M1 a Marcel-style average of the player's own recent wicket component (plan I33); M2 the project's base
predictors, ordinary least squares, walk-forward; M3 M2 plus batting position and phase shares.
H1 (batting) and H2 (bowling): M2 has r > 0. A hypothesis is supported if r >= 0.10, the two-way 95% lower bound is above 0, and the
Holm-adjusted permutation p-value is below 0.05. If supported, M2 is kept over M1 only if it gains >= 0.03 in r with the paired
two-way interval above zero (complexity rule)."""

import numpy as np
import pandas as pd

from . import forecast, marcel, varlog
from .config import DRAWS, EVAL_FROM, RESULTS
from .stats import bootstrap_two_way, holm, interval

POSITION = ["pos_mean", "pos_top", "ph0_share", "ph2_share"]
MARGIN, GAIN = 0.10, 0.03


def correlation(E, col, target="y_wk", draws=DRAWS):
    """r with a two-way 95% interval."""
    f = lambda g: dict(r=g[col].corr(g[target]))
    b = bootstrap_two_way(E[["pid", "season", col, target]], f, draws=draws)
    lo, hi = np.percentile(b.r, [2.5, 97.5])
    return f(E)["r"], float(lo), float(hi)


def permutation_p(E, col, target="y_wk", draws=2000, seed=0):
    """Share of within-season shuffles of the target that correlate at least as well as the real one."""
    rng = np.random.default_rng(seed)
    real = E[col].corr(E[target])
    groups = [g.index.values for _, g in E.groupby(["side", "season"])]
    y = E[target].values
    x = E[col].values
    n = 0
    for _ in range(draws):
        yp = y.copy()
        for idx in groups:
            yp[idx] = y[rng.permutation(idx)]
        n += np.corrcoef(x, yp)[0, 1] >= real
    return (n + 1) / (draws + 1)


def primary(E, draws=DRAWS, perms=2000):
    """E: evaluation rows with columns side, season, pid, y_wk, m1, m2. Returns the table of the two primary hypotheses and the complexity check."""
    rows = []
    for side, g in E.groupby("side"):
        g = g.reset_index(drop=True)
        r, lo, hi = correlation(g, "m2", draws=draws)
        p = permutation_p(g, "m2", draws=perms)
        r1, lo1, hi1 = correlation(g, "m1", draws=draws)
        diff = lambda t: dict(d=t.m2.corr(t.y_wk) - t.m1.corr(t.y_wk))
        bd = bootstrap_two_way(g[["pid", "season", "m1", "m2", "y_wk"]], diff, draws=draws).d
        dlo, dhi = np.percentile(bd, [2.5, 97.5])
        rows.append(
            dict(
                side=side,
                n=len(g),
                r_m2=r,
                lo=lo,
                hi=hi,
                p_perm=p,
                r_m1=r1,
                lo_m1=lo1,
                hi_m1=hi1,
                m2_minus_m1=diff(g)["d"],
                diff_lo=dlo,
                diff_hi=dhi,
            )
        )
    R = pd.DataFrame(rows)
    R["p_holm"], _ = holm(R.p_perm.values)
    R["supported"] = (R.r_m2 >= MARGIN) & (R.lo > 0) & (R.p_holm < 0.05)
    R["m2_kept_over_m1"] = R.supported & (R.m2_minus_m1 >= GAIN) & (R.diff_lo > 0)
    return R


def raw_target():
    """Season mean of the raw dismissal indicator, signed so that fewer dismissals is better (batting: per ball faced; bowling: per legal ball)."""
    from . import asof, context
    from .config import FORECAST_SEASONS, SPLIT

    rows = []
    for s in FORECAST_SEASONS:
        t = context.frame(asof.AsOf(SPLIT, s))
        t = t[t.season == s]
        for side, key, sign, f in (("bat", "batter_pid", -1.0, t[t.faced == 1]), ("bowl", "bowler_pid", 1.0, t)):
            g = f.groupby(key).W.mean() * sign
            rows.append(pd.DataFrame({"side": side, "season": s, "pid": g.index, "y_rawwk": g.values}))
    R = pd.concat(rows, ignore_index=True)
    return R.assign(y_rawwk=R.y_rawwk - R.groupby(["side", "season"]).y_rawwk.transform("mean"))


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    varlog.reset("I02")
    D, _, _ = forecast.build()
    D = forecast.prepare(D)
    D["m2"] = forecast.chained(D, "ols", forecast.BLEND, "y_wk")[0]
    D["m3"] = forecast.chained(D, "ols", forecast.BLEND + POSITION, "y_wk")[0]
    D["m4"] = forecast.chained(
        D, "ols", forecast.BLEND + [c for c in forecast.GRANULAR if c not in forecast.BLEND], "y_wk"
    )[0]  # with the granular predictors
    D["m5"] = forecast.chained(D, "ols", ["effect_split", "runs_ipl", "log_prior_ipl", "log_recent"], "y_wk")[
        0
    ]  # IPL history only
    D = D.merge(raw_target(), on=["side", "season", "pid"], how="left")
    D["m6"] = forecast.chained(D.fillna({"y_rawwk": 0.0}), "ols", forecast.BLEND, "y_rawwk")[
        0
    ]  # raw dismissal rate as the target
    prev = (
        D[["side", "pid", "season", "y_wk"]].assign(season=lambda d: d.season + 1).rename(columns={"y_wk": "y_wk_prev"})
    )
    D = D.merge(prev, on=["side", "pid", "season"], how="left")
    Dm = marcel.targets()
    H = marcel.history_sums()
    key = ["side", "season", "pid"]
    m1, _ = marcel.marcel(Dm, H, target="y_wk")
    D = D.merge(Dm.assign(m1=m1)[key + ["m1"]], on=key, how="left")
    D["prior_seasons"] = D.groupby(["side", "pid"]).season.transform(
        lambda s: s.map(lambda x: ((s < x) & (s >= x - 3)).sum())
    )
    E = D[D.season >= EVAL_FROM].reset_index(drop=True)
    R = primary(E)
    R.round(4).to_csv(RESULTS / "wicket_forecast.csv", index=False)
    for _, r in R.iterrows():
        varlog.log(
            "I02",
            f"primary|{r.side}|M2",
            f"supported={r.supported}",
            r.r_m2,
            r.lo,
            r.hi,
            "primary",
            f"perm p={r.p_perm:.4f}, Holm {r.p_holm:.4f}; M2-M1 {r.m2_minus_m1:+.3f} [{r.diff_lo:+.3f},{r.diff_hi:+.3f}]",
        )
    print(R.round(3).T.to_string())
    variants(E, D)


def variants(E, D):
    for label, mask in (
        ("n >= 120", E.n >= 120),
        ("n >= 240", E.n >= 240),
        ("three prior seasons", E.prior_seasons >= 3),
    ):
        for side, g in E[mask].groupby("side"):
            r, lo, hi = correlation(g.reset_index(drop=True), "m2", draws=500)
            varlog.log("I02", f"variant|{side}|{label}", label, r, lo, hi)
    for side, g in E.groupby("side"):
        g = g.reset_index(drop=True)
        for col, label in (
            ("m3", "M3: with position and phase shares"),
            ("m1", "M1: own recent wicket component (Marcel)"),
            ("m4", "with the granular predictors"),
            ("m5", "IPL history only"),
        ):
            r, lo, hi = correlation(g, col, draws=500)
            varlog.log("I02", f"variant|{side}|{col}", label, r, lo, hi)
        if "y_rawwk" in g and g.y_rawwk.notna().any():
            r, lo, hi = correlation(
                g.dropna(subset=["m6", "y_rawwk"]).reset_index(drop=True), "m6", target="y_rawwk", draws=500
            )
            varlog.log("I02", f"variant|{side}|raw dismissal rate", "raw dismissal rate as the target", r, lo, hi)
        h = g.dropna(subset=["y_wk_prev"]).reset_index(drop=True)
        if len(h) > 50:
            r, lo, hi = correlation(h, "m2", target="y_wk_prev", draws=500)
            varlog.log(
                "I02",
                f"control|{side}|placebo target",
                "M2 against the PREVIOUS season's wicket component (a pipeline check)",
                r,
                lo,
                hi,
                status="control",
            )
        role = (
            g.groupby(["side", "season"]).pos_mean.transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=False))
            if side == "bat"
            else g.groupby(["side", "season"]).ph2_share.transform(
                lambda s: pd.qcut(s.rank(method="first"), 3, labels=False)
            )
        )
        h = g.assign(
            y=g.y_wk - g.groupby(["season", role]).y_wk.transform("mean"),
            p=g.m2 - g.groupby(["season", role]).m2.transform("mean"),
        )
        r, lo, hi = correlation(h.rename(columns={"p": "m2r", "y": "yr"}), "m2r", target="yr", draws=500)
        varlog.log(
            "I02",
            f"variant|{side}|within role",
            "centred within season x tertile of position (bat) or death share (bowl)",
            r,
            lo,
            hi,
        )
        rng = np.random.default_rng(0)
        sh = g.groupby(["side", "season"]).m2.transform(lambda s: rng.permutation(s.values))
        varlog.log(
            "I02",
            f"control|{side}|shuffled players",
            "M2 forecasts shuffled within season",
            float(np.corrcoef(sh, g.y_wk)[0, 1]),
            status="control",
        )
        full = g.m2.corr(g.y_full)
        runs = g.m2.corr(g.y_runs)
        varlog.log(
            "I02",
            f"control|{side}|M2 vs other targets",
            "r of the wicket-component forecast with y_runs and y_full",
            float(runs),
            float(full),
            status="control",
            note="lo=y_full r",
        )
