"""Is a context-adjusted rating as repeatable as the raw statistic it is meant to improve on, once era drift is removed?

Sample: the same player in the same league in adjacent seasons, at least 120 balls in both, non-IPL leagues pooled (primary; the IPL
is secondary because it has already been looked at). Each sample is centred within league x season, then Pearson r is taken between
the two samples. Four primary tests, adjusted minus raw, with player-and-season (two-way) bootstrap intervals:

  1 batting  runs_residual  minus strike rate        3 batting  full_residual  minus raw_net (runs - c * wickets per ball)
  2 bowling  runs_residual  minus economy            4 bowling  full_residual  minus raw_net

c is the delivery-weighted mean wicket value at the 2025 cutoff. Decision per test: EQUIVALENT if the 95% interval lies inside
+-0.15, BETTER if its lower bound is above 0, WORSE if its upper bound is below 0, else INCONCLUSIVE. Equivalence also needs a
Holm-adjusted TOST p-value below 0.05 across the four tests. SUCCESS needs tests 1 and 2 both EQUIVALENT or BETTER."""

import numpy as np
import pandas as pd

from . import asof, context, features, varlog
from .config import DERIVED, DRAWS, POOLED, RESULTS
from .stats import bootstrap_two_way, holm, interval

MARGIN = 0.15
MIN_BALLS = 120
TESTS = [
    ("bat", "runs_residual", "strike_rate"),
    ("bowl", "runs_residual", "economy"),
    ("bat", "full_residual", "raw_net"),
    ("bowl", "full_residual", "raw_net"),
]


def sample_stats(frame, cost):
    """One row per league x season x player x side: n and the statistics. frame: as-of deliveries with xr, x."""
    out = []
    g = frame.assign(net=frame.R - cost * frame.W)
    for side, key in (("bat", "batter_pid"), ("bowl", "bowler_pid")):
        f = g[g.faced == 1] if side == "bat" else g
        a = f.groupby(["league", "season", key])
        T = (
            pd.DataFrame(
                {
                    "n": a.size(),
                    "runs": a.runs_bat.sum() if side == "bat" else a.R.sum(),
                    "legal": a.legal.sum(),
                    "runs_residual": a.xr.mean(),
                    "full_residual": a.x.mean(),
                    "raw_net": a.net.mean(),
                    "pos": a.bat_pos.mean(),
                    "pp": a.phase.apply(lambda s: (s == 0).mean()),
                    "death": a.phase.apply(lambda s: (s == 2).mean()),
                }
            )
            .reset_index()
            .rename(columns={key: "pid"})
        )
        if side == "bat":
            T["strike_rate"] = T.runs / T.n * 100
            T["role"] = np.select([T.pos <= 2.6, T.pos <= 5.5], ["open", "mid"], "low")
        else:
            T["economy"] = -T.runs / T.legal.clip(lower=1) * 6
            for c in ("runs_residual", "full_residual", "raw_net"):
                T[c] = -T[c]
            T["role"] = np.select([T.death >= 0.35, T.pp >= 0.4], ["death", "pp"], "mid")
        if side == "bat":
            pass
        out.append(T.assign(side=side))
    return pd.concat(out, ignore_index=True)


def wicket_cost(k=2025):
    return float(context.residuals(asof.AsOf(POOLED, k)).V.mean())


def build_pairs(lag=1, cost=None, first=2013, last=2026):
    """Pairs (A: season s, B: season s+lag) from the model fitted as of s+lag, for every league."""
    cost = wicket_cost() if cost is None else cost
    rows = []
    for k in range(first + lag, last + 1):
        frame = context.frame(asof.AsOf(POOLED, k))
        S = sample_stats(frame, cost)
        A, B = S[S.season == k - lag], S[S.season == k]
        key = ["league", "side", "pid"]
        P = A.merge(B, on=key, suffixes=("_A", "_B"))
        P = P[(P.n_A >= MIN_BALLS) & (P.n_B >= MIN_BALLS)].assign(season=k - lag, lag=lag)
        rows.append(P)
        print("repeat_fair", lag, k, flush=True)
    return pd.concat(rows, ignore_index=True)


def centre(P, metrics, by=("league", "season")):
    """Centre both samples of each pair within league x season (and optionally role)."""
    P = P.copy()
    cols = [f"{m}_{x}" for m in metrics for x in "AB"]
    P[cols] = P[cols] - P.groupby(list(by))[cols].transform("mean")
    return P


def difference_draws(P, adjusted, raw, draws=DRAWS, spearman=False):
    """Paired difference in r (adjusted minus raw) and its two-way bootstrap draws."""
    cols = ["pid", "season", f"{adjusted}_A", f"{adjusted}_B", f"{raw}_A", f"{raw}_B"]
    method = "spearman" if spearman else "pearson"
    f = lambda t: dict(
        d=t[f"{adjusted}_A"].corr(t[f"{adjusted}_B"], method=method) - t[f"{raw}_A"].corr(t[f"{raw}_B"], method=method)
    )
    return f(P)["d"], bootstrap_two_way(P[cols], f, draws=draws).d.values


def decide(point, draws, margin=MARGIN):
    lo, hi = np.percentile(draws, [2.5, 97.5])
    label = (
        "EQUIVALENT"
        if (lo > -margin and hi < margin)
        else "BETTER"
        if lo > 0
        else "WORSE"
        if hi < 0
        else "INCONCLUSIVE"
    )
    if label == "EQUIVALENT" and lo > 0:
        label = "BETTER"
    p_tost = max(float((draws <= -margin).mean()), float((draws >= margin).mean())) + 1.0 / (len(draws) + 1)
    return dict(diff=point, lo=lo, hi=hi, label=label, p_tost=p_tost)


def primary_tests(P, draws=DRAWS):
    """The four pre-specified tests on pairs P (already restricted to the primary sample)."""
    rows = []
    for side, adjusted, raw in TESTS:
        Q = P[P.side == side]
        Q = centre(Q, [adjusted, raw])
        point, d = difference_draws(Q, adjusted, raw, draws)
        rows.append(
            dict(side=side, adjusted=adjusted, raw=raw, pairs=len(Q), players=Q.pid.nunique(), **decide(point, d))
        )
    R = pd.DataFrame(rows)
    R["p_tost_holm"], _ = holm(R.p_tost.values)
    R["equivalence_supported"] = R.p_tost_holm < 0.05
    first_two = R.iloc[:2]
    R.attrs["success"] = bool(
        first_two.label.isin(["EQUIVALENT", "BETTER"]).all()
        and (first_two.equivalence_supported | (first_two.label == "BETTER")).all()
    )
    return R


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    varlog.reset("repeatability")
    P = build_pairs(1)
    P.to_parquet(DERIVED / "repeat_pairs.parquet")  # reused by the intent analysis
    non_ipl = P[P.league != "ipl"]
    R = primary_tests(non_ipl)
    R.round(4).to_csv(RESULTS / "repeatability_fair.csv", index=False)
    for _, r in R.iterrows():
        varlog.log(
            "repeatability",
            f"primary|{r.side}|{r.adjusted}-{r.raw}",
            f"non-IPL leagues, {r.label}",
            r["diff"],
            r.lo,
            r.hi,
            "primary",
            f"Holm TOST p={r.p_tost_holm:.3f}",
        )
    varlog.log(
        "repeatability",
        "success_rule",
        "tests 1 and 2 both EQUIVALENT or BETTER (Holm)",
        float(R.attrs["success"]),
        status="primary",
    )
    print(R.round(3).to_string(index=False))
    print("SUCCESS" if R.attrs["success"] else "NOT SUCCESS")
    variants(P)


def variants(P):
    # secondary: the IPL, each league, thresholds, season x role, rank correlation, excluding 2020-21, other wicket costs
    sets = {"IPL only": P[P.league == "ipl"], "all leagues": P}
    for lg in sorted(set(P.league)):
        sets[f"league {lg}"] = P[P.league == lg]
    sets["non-IPL excluding 2020-21"] = P[(P.league != "ipl") & ~P.season.isin([2020, 2021])]
    for m in (60, 240):
        sets[f"non-IPL, at least {m} balls"] = P[(P.league != "ipl") & (P.n_A >= m) & (P.n_B >= m)]
    for label, Q in sets.items():
        if label.startswith("league") and len(Q) < 80:
            varlog.log("repeatability", f"variant|{label}", "too few pairs", status="dropped", note=f"{len(Q)} pairs")
            continue
        R = primary_tests(Q, draws=500)
        for _, r in R.iterrows():
            varlog.log(
                "repeatability",
                f"variant|{label}|{r.side}|{r.adjusted}-{r.raw}",
                f"{label}: {r.label}",
                r["diff"],
                r.lo,
                r.hi,
                "secondary",
            )
    Q = P[P.league != "ipl"]
    for side, adjusted, raw in TESTS:
        S = Q[Q.side == side]
        S = centre(S, [adjusted, raw], by=("league", "season", "role_A"))
        point, d = difference_draws(S, adjusted, raw, 500)
        varlog.log(
            "repeatability",
            f"variant|season x role|{side}|{adjusted}-{raw}",
            "centred within league x season x role",
            point,
            *np.percentile(d, [2.5, 97.5]),
        )
        S = centre(Q[Q.side == side], [adjusted, raw])
        point, d = difference_draws(S, adjusted, raw, 500, spearman=True)
        varlog.log(
            "repeatability",
            f"variant|spearman|{side}|{adjusted}-{raw}",
            "rank correlation",
            point,
            *np.percentile(d, [2.5, 97.5]),
        )
    # controls: lag-2 placebo (repeatability must fall with distance), shuffled players (r ~ 0)
    P2 = build_pairs(2, cost=wicket_cost())
    for lag, PP in ((1, P), (2, P2)):
        for side, adjusted, raw in TESTS[:2]:
            S = centre(PP[(PP.league != "ipl") & (PP.side == side)], [adjusted, raw])
            for m in (adjusted, raw):
                varlog.log(
                    "repeatability",
                    f"control|lag{lag}|{side}|{m}",
                    "placebo: repeatability by distance (must fall with lag)",
                    S[f"{m}_A"].corr(S[f"{m}_B"]),
                    status="control",
                )
    rng = np.random.default_rng(0)
    for side, adjusted, raw in TESTS[:2]:
        S = centre(Q[Q.side == side], [adjusted, raw])
        for m in (adjusted, raw):
            varlog.log(
                "repeatability",
                f"control|shuffled|{side}|{m}",
                "players shuffled within league x season",
                S[f"{m}_A"].corr(pd.Series(rng.permutation(S[f"{m}_B"].values), index=S.index)),
                status="control",
            )
    # the like-for-like comparison depends on the wicket cost chosen: sweep it (tests 3 and 4 only)
    for c in (0.0, 2.0, 4.0, 4.7, 6.0, 9.0):
        Pc = build_pairs(1, cost=c)
        Pc = Pc[Pc.league != "ipl"]
        for side, adjusted, raw in TESTS[2:]:
            S = centre(Pc[Pc.side == side], [adjusted, raw])
            point, d = difference_draws(S, adjusted, raw, 500)
            varlog.log(
                "repeatability",
                f"variant|cost {c}|{side}|{adjusted}-{raw}",
                f"wicket cost {c} runs",
                point,
                *np.percentile(d, [2.5, 97.5]),
            )
    # the earlier IPL-only specifications (joint, split), from the corrected repeatability table
    path = RESULTS / "repeatability_compare.csv"
    if path.exists():
        C = pd.read_csv(path)
        for _, r in C[(C.design == "adjacent") & (C.adjust == "season")].iterrows():
            varlog.log(
                "repeatability",
                f"variant|IPL {r.rating}|{r.side}|{r.comparison}",
                f"IPL, {r.rating} specification",
                r["diff"],
                r.lo,
                r.hi,
            )
