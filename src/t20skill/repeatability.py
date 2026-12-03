"""Does adjusting for context make a rating steadier than raw statistics? Same players, two samples, one correlation.

Adjacent seasons: >= 120 deliveries in both. Split halves (odd/even matches of a season): >= 60 in each."""

import numpy as np
import pandas as pd

from . import asof, context
from .config import FIRST_SEASON, JOINT, LAST_SEASON, PENALTIES, RESULTS, SPLIT
from .effects import fit_effects, fit_split
from .stats import bootstrap_two_way, interval, shrink

METRICS = {
    "bat": ["strike_rate", "strike_rate_shrunk", "boundary_rate", "dot_rate", "average"],
    "bowl": ["economy", "economy_shrunk", "wicket_rate", "dot_rate", "average"],
}
RATING = ["raw_net", "runs_residual", "runs_effect", "full_residual", "full_effect_unshrunk", "full_effect"]
NOT_OUT = ("retired hurt", "retired not out")
ADJUST = (
    "pooled",
    "season",
    "season_role",
)  # "pooled" is the original, flawed design: kept so the before/after is visible


def dismissals(d):
    """Times each player was dismissed in these deliveries, by the player the scorer marks out: run-outs and the non-striker
    included, retirements not."""
    return d[d.out_pid.notna() & ~d.out_kind.isin(NOT_OUT)].groupby("out_pid").size()


def sample_stats(spec, d, k, cost=None):
    """Raw statistics and ratings for every player in ONE sample of deliveries. cost: runs charged per wicket in the unadjusted
    like-for-like comparator `raw_net` (default: this sample's mean wicket value)."""
    cost = float(d.V.mean()) if cost is None else cost
    if spec is SPLIT:
        full = fit_split(d, d.xr, d.x - d.xr, k)
        p = PENALTIES["split"]
        runs = fit_effects(d, d.xr, k, p["batter_runs"], p["bowler_runs"])
    else:
        p = PENALTIES["joint"]
        full = fit_effects(d, d.x, k, p["batter"], p["bowler"])
        runs = fit_effects(d, d.xr, k, p["batter"], p["bowler"])
    unshrunk = fit_effects(d, d.x, k, 1.0, 1.0)
    out = dismissals(d)
    f = d[d.faced == 1].assign(dot=lambda v: v.runs_bat == 0)
    g = f.groupby("batter_pid")
    n, total = g.size(), g.runs_bat.sum()
    pos = d.drop_duplicates(["match_id", "innings", "batter_pid"]).groupby("batter_pid").bat_pos.mean().reindex(n.index)
    net = (f.R - cost * f.W).groupby(f.batter_pid).mean()
    bat = pd.DataFrame(
        {
            "n": n,
            "strike_rate": total / n * 100,
            "strike_rate_shrunk": shrink(total, n, f.runs_bat.var()) * 100,
            "boundary_rate": g.is_boundary.mean(),
            "dot_rate": -g.dot.mean(),
            "average": total / out.reindex(n.index).fillna(0).clip(lower=1),
            "raw_net": net,
            "runs_residual": g.xr.mean(),
            "full_residual": g.x.mean(),
            "role": pd.cut(pos, [0, 2.6, 5.5, 99], labels=["open", "mid", "low"]).astype(str),
        }
    )
    h = d.assign(dot=d.R == 0)
    g = h.groupby("bowler_pid")
    n, total, legal = g.size(), g.R.sum(), g.legal.sum()
    death, pp = g.phase.apply(lambda s: (s == 2).mean()), g.phase.apply(lambda s: (s == 0).mean())
    bnet = (h.R - cost * h.W).groupby(h.bowler_pid).mean()
    bowl = pd.DataFrame(
        {
            "n": n,
            "economy": -total / legal * 6,
            "economy_shrunk": -shrink(total, legal, h.R.var()) * 6,
            "wicket_rate": g.W.sum() / legal,
            "dot_rate": g.dot.mean(),
            "average": -total / g.W.sum().clip(lower=1),
            "raw_net": -bnet,
            "runs_residual": -g.xr.mean(),
            "full_residual": -g.x.mean(),
            "role": np.where(death >= 0.35, "death", np.where(pp >= 0.4, "pp", "mid")),
        }
    )[legal > 0]
    for side, T in (("bat", bat), ("bowl", bowl)):
        for c, e in (("runs_effect", runs), ("full_effect_unshrunk", unshrunk), ("full_effect", full)):
            T[c] = e[f"{side}_eff"].reindex(T.index)
    return {"bat": bat, "bowl": bowl}


def season(spec, k, s):
    """Season s seen through the context model of season k."""
    d = context.frame(asof.AsOf(spec, k))
    return d[d.season == s]


def pairs(spec, seasons=range(FIRST_SEASON, LAST_SEASON + 1)):
    """Every (sample A, sample B) pair of one player, both designs."""
    rows = []

    def add(design, s, A, B, least):
        for side in ("bat", "bowl"):
            a, b = A[side], B[side]
            cols = METRICS[side] + RATING
            ok = [p for p in a.index.intersection(b.index) if a.n[p] >= least and b.n[p] >= least]
            rows.append(
                a.loc[ok, cols + ["role"]]
                .add_suffix("_A")
                .join(b.loc[ok, cols].add_suffix("_B"))
                .assign(design=design, side=side, season=s)
                .rename_axis("pid")
                .reset_index()
            )

    for s in seasons:
        d = season(spec, s, s)
        order = d.drop_duplicates("match_id").sort_values(["date", "match_id"]).match_id
        odd = d.match_id.isin(set(order.iloc[0::2]))
        add("split_half", s, sample_stats(spec, d[odd], s), sample_stats(spec, d[~odd], s), 60)
        if s + 1 in seasons:
            add(
                "adjacent",
                s,
                sample_stats(spec, season(spec, s + 1, s), s),
                sample_stats(spec, season(spec, s + 1, s + 1), s + 1),
                120,
            )
        print("repeatability", spec.name, s, flush=True)
    return pd.concat(rows, ignore_index=True)


def demean_pairs(g, cols, how):
    """Remove league-wide drift from both samples of every pair. 'season': subtract the season mean; 'season_role': the season x
    role mean. The pair's season is the season of sample A; sample B is the same players one season later, so it is centred
    within the same pairs, not against all players."""
    h = g.copy()
    v = [f"{c}_{x}" for c in cols for x in "AB"]
    if how == "season":
        h[v] = h[v] - h.groupby("season")[v].transform("mean")
    elif how == "season_role":
        h[v] = h[v] - h.groupby(["season", "role_A"])[v].transform("mean")
    elif how != "pooled":
        raise ValueError(how)
    return h, v


def table(P, draws=1000):
    out = []
    for (design, side), g in P.groupby(["design", "side"]):
        cols = METRICS[side] + RATING
        for how in ADJUST:
            f, v = demean_pairs(g, cols, how)
            corr = lambda t: {c: t[f"{c}_A"].corr(t[f"{c}_B"]) for c in cols}
            r, b = corr(f), bootstrap_two_way(f[["pid", "season"] + v], corr, draws=draws)
            lo, hi = interval(b)
            out += [
                dict(
                    design=design,
                    side=side,
                    adjust=how,
                    metric=c,
                    r=r[c],
                    lo=lo[c],
                    hi=hi[c],
                    pairs=len(f),
                    players=f.pid.nunique(),
                )
                for c in cols
            ]
    return pd.DataFrame(out)


COMPARE = {
    "bat": [
        ("runs_residual", "strike_rate"),
        ("runs_effect", "strike_rate"),
        ("full_residual", "raw_net"),
        ("full_effect", "raw_net"),
        ("full_effect", "strike_rate"),
    ],
    "bowl": [
        ("runs_residual", "economy"),
        ("runs_effect", "economy"),
        ("full_residual", "raw_net"),
        ("full_effect", "raw_net"),
        ("full_effect", "economy"),
    ],
}


def compare(P, how="season", draws=1000):
    """Paired differences in repeatability, adjusted minus raw, with two-way intervals (same draws for both)."""
    out = []
    for (design, side), g in P.groupby(["design", "side"]):
        cols = METRICS[side] + RATING
        f, v = demean_pairs(g, cols, how)
        pairs_ = COMPARE[side]
        diff = lambda t: {f"{a}-{b}": t[f"{a}_A"].corr(t[f"{a}_B"]) - t[f"{b}_A"].corr(t[f"{b}_B"]) for a, b in pairs_}
        d0, b = diff(f), bootstrap_two_way(f[["pid", "season"] + v], diff, draws=draws)
        lo, hi = interval(b)
        out += [
            dict(design=design, side=side, adjust=how, comparison=k, diff=d0[k], lo=lo[k], hi=hi[k], pairs=len(f))
            for k in d0
        ]
    return pd.DataFrame(out)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    T, C = [], []
    for spec in (JOINT, SPLIT):
        P = pairs(spec)
        T.append(table(P).assign(rating=spec.name))
        C.append(compare(P).assign(rating=spec.name))
    T, C = pd.concat(T), pd.concat(C)
    T.round(4).to_csv(RESULTS / "repeatability.csv", index=False)
    C.round(4).to_csv(RESULTS / "repeatability_compare.csv", index=False)
    print(
        T[(T.adjust == "season") & (T.design == "adjacent")]
        .pivot_table(index=["side", "metric"], columns="rating", values="r")
        .round(3)
        .to_string()
    )
