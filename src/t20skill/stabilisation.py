"""How noisy is one season? Reliability, the ceiling on a one-season forecast correlation, and stabilisation points.

A player-season mean = skill + match-level noise + ball-level noise. Five ways to estimate reliability and the ceiling
sqrt(reliability) are compared; they differ in how they treat the structure of matches:

  odd_even   the published one: odd versus even matches of the season, Spearman-Brown. Halves are unequal for most players
             and the split is one arbitrary draw.
  random     mean over random splits of the season's matches into two halves.
  balanced   each player's own matches split into two halves of nearly equal balls (random order, greedy), mean over splits.
  cluster    variance components: noise variance of a player-season mean from the spread of its match totals, leverage-corrected
             (HC2); reliability = 1 - mean noise variance / variance of the observed means. Needs no split.
  jackknife  the same noise variance from deleting one match at a time.

The simulation in tests/test_stabilisation.py plants a known skill spread, match effect and ball noise. Persistent within-season
form would make every estimator too high; nothing here can detect that."""

import numpy as np
import pandas as pd

from . import asof, context, features
from .config import DRAWS, EVAL_FROM, LAST_SEASON, MIN_TARGET_DELIVERIES, RESULTS, SEED, SPLIT
from . import varlog
from .stats import bootstrap_two_way, interval

ESTIMATORS = ["odd_even", "random", "balanced", "cluster", "jackknife"]


def match_table(frame, side, col="xr", minimum=MIN_TARGET_DELIVERIES):
    """One row per player x season x match: balls n and the sum s of `col` over them. frame: deliveries of target seasons with
    `col` attached. Players are kept if they have at least `minimum` balls in the season."""
    key = features.KEY[side]
    f = frame[frame.faced == 1] if side == "bat" else frame
    z = f[col] * features.SIGN[side]
    M = (
        pd.DataFrame({"pid": f[key].values, "season": f.season.values, "match_id": f.match_id.values, "z": z.values})
        .groupby(["pid", "season", "match_id"])
        .z.agg(s="sum", n="size")
        .reset_index()
    )
    tot = M.groupby(["pid", "season"]).n.transform("sum")
    return M[tot >= minimum].reset_index(drop=True)


def _season_demean(df, cols):
    df = df.copy()
    df[cols] = df[cols] - df.groupby("season")[cols].transform("mean")
    return df


def _from_halves(H):
    """H: player-season rows with half means a, b. Returns (split-half r, reliability, ceiling) after season centring."""
    H = _season_demean(H.dropna(subset=["a", "b"]), ["a", "b"])
    r = H.a.corr(H.b)
    rel = 2 * r / (1 + r)
    return r, rel, float(np.sqrt(max(rel, 0.0)))


def _half_means(M, in_a):
    g = (
        M.assign(
            sa=np.where(in_a, M.s, 0.0),
            na=np.where(in_a, M.n, 0),
            sb=np.where(in_a, 0.0, M.s),
            nb=np.where(in_a, 0, M.n),
        )
        .groupby(["pid", "season"])[["sa", "na", "sb", "nb"]]
        .sum()
    )
    return pd.DataFrame({"a": g.sa / g.na.where(g.na > 0), "b": g.sb / g.nb.where(g.nb > 0)}).reset_index()


def odd_even(M):
    """The published split: sorted match ids of each season, alternating."""
    in_a = np.zeros(len(M), bool)
    for s, idx in M.groupby("season").groups.items():
        ids = sorted(M.loc[idx, "match_id"].unique())
        in_a[M.index.get_indexer(idx)] = M.loc[idx, "match_id"].isin(set(ids[0::2])).values
    return _from_halves(_half_means(M, in_a))


def random_split(M, rng):
    in_a = np.zeros(len(M), bool)
    for s, idx in M.groupby("season").groups.items():
        ids = M.loc[idx, "match_id"].unique()
        pick = set(rng.permutation(ids)[: len(ids) // 2])
        in_a[M.index.get_indexer(idx)] = M.loc[idx, "match_id"].isin(pick).values
    return _from_halves(_half_means(M, in_a))


def balanced_split(M, rng):
    """Each player-season: shuffle their matches, give each to the half that currently has fewer balls."""
    in_a = np.zeros(len(M), bool)
    for _, idx in M.groupby(["pid", "season"]).indices.items():
        na = nb = 0
        for j in rng.permutation(idx):
            if na <= nb:
                in_a[j], na = True, na + M.n.values[j]
            else:
                nb += M.n.values[j]
    return _from_halves(_half_means(M, in_a))


def noise_and_mean(M, how="cluster"):
    """Per player-season: mean ybar and the variance of that mean (HC2-corrected cluster, or delete-one-match jackknife)."""
    g = M.groupby(["pid", "season"])
    N, S, J = g.n.transform("sum"), g.s.transform("sum"), g.n.transform("size")
    ybar = S / N
    if how in ("cluster", "cluster_hc0"):
        lev = (
            (1 - M.n / N).clip(lower=1e-9) if how == "cluster" else 1.0
        )  # leverage (HC2) correction; hc0 is the uncorrected sensitivity row
        resid2 = (M.s - M.n * ybar) ** 2 / lev
        v = resid2.groupby([M.pid, M.season]).sum() / (N.groupby([M.pid, M.season]).first() ** 2)
        v = v.where(J.groupby([M.pid, M.season]).first() > 1)
    else:
        loo = (S - M.s) / (N - M.n).clip(lower=1)  # mean without match j
        dev = (loo - loo.groupby([M.pid, M.season]).transform("mean")) ** 2
        Jf = J.groupby([M.pid, M.season]).first()
        v = dev.groupby([M.pid, M.season]).sum() * (Jf - 1) / Jf
        v = v.where(Jf > 1)
    out = pd.DataFrame(
        {"ybar": ybar.groupby([M.pid, M.season]).first(), "v": v, "n": N.groupby([M.pid, M.season]).first()}
    ).reset_index()
    return out.dropna(subset=["v"])


def ceiling_from_rows(F):
    """F: rows with season, ybar, v. Ceiling = sqrt(1 - mean noise variance / variance of the (season-centred) observed means)."""
    F = _season_demean(F, ["ybar"])
    rel = 1 - F.v.mean() / F.ybar.var(ddof=1)
    return dict(reliability=rel, ceiling=float(np.sqrt(max(rel, 0.0))))


def all_estimates(M, reps=100, seed=SEED):
    rng = np.random.default_rng(seed)
    r, rel, c = odd_even(M)
    out = {"odd_even": dict(reliability=rel, ceiling=c, split_half=r)}
    for name, fn in (("random", random_split), ("balanced", balanced_split)):
        rs = np.array([fn(M, rng)[0] for _ in range(reps)])
        rr = rs.mean()
        rl = 2 * rr / (1 + rr)
        out[name] = dict(
            reliability=rl,
            ceiling=float(np.sqrt(max(rl, 0))),
            split_half=rr,
            ceiling_lo=float(np.sqrt(max(2 * np.quantile(rs, 0.025) / (1 + np.quantile(rs, 0.025)), 0))),
            ceiling_hi=float(np.sqrt(max(2 * np.quantile(rs, 0.975) / (1 + np.quantile(rs, 0.975)), 0))),
        )
    for name in ("cluster", "cluster_hc0", "jackknife"):
        out[name] = ceiling_from_rows(noise_and_mean(M, name))
    return out


def interval_for(M, how="cluster", draws=DRAWS):
    F = noise_and_mean(M, how)
    b = bootstrap_two_way(F[["pid", "season", "ybar", "v"]], lambda f: ceiling_from_rows(f), draws=draws)
    lo, hi = interval(b)
    return float(lo["ceiling"]), float(hi["ceiling"])


def half_reliability_point(rel, n_bar):
    """Balls at which reliability would be one half, extrapolating n/(n+k) from the observed reliability at the mean sample."""
    return float(n_bar * (1 - rel) / rel) if rel > 0 else float("nan")


STATS = {
    "bat": {
        "runs_residual": "xr",
        "wicket_component": "wk",
        "runs_per_ball": "runs_bat",
        "boundary_rate": "is_boundary",
        "dot_rate": "dot",
        "wicket_rate": "W",
        "bowled_or_lbw_rate": "ctrl",
    },
    "bowl": {
        "runs_residual": "xr",
        "wicket_component": "wk",
        "runs_per_ball": "R",
        "boundary_rate": "is_boundary",
        "dot_rate": "dot",
        "wicket_rate": "W",
        "bowled_or_lbw_rate": "ctrl",
    },
}


def target_frame(seasons=range(EVAL_FROM, LAST_SEASON + 1)):
    """Deliveries of each target season with the context residuals of the model fitted through that season (as the targets are)."""
    out = []
    for s in seasons:
        t = context.frame(asof.AsOf(SPLIT, s))
        out.append(
            t[t.season == s].assign(
                wk=lambda d: d.x - d.xr,
                dot=lambda d: (d.runs_bat == 0).astype(float),
                ctrl=lambda d: d.out_kind.isin(["bowled", "lbw"]).astype(float),
            )
        )
    return pd.concat(out, ignore_index=True)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    varlog.reset("stabilisation")
    T = target_frame()
    ceil, stab = [], []
    for side in ("bat", "bowl"):
        for stat, col in STATS[side].items():
            M = match_table(T, side, col)
            est = all_estimates(M)
            for name, e in est.items():
                row = dict(
                    side=side,
                    statistic=stat,
                    estimator=name,
                    players=M.pid.nunique(),
                    player_seasons=M.groupby(["pid", "season"]).ngroups,
                    **e,
                )
                if name in ("cluster", "jackknife"):
                    row["ceiling_lo"], row["ceiling_hi"] = interval_for(M, name)
                ceil.append(row)
                varlog.log(
                    "stabilisation",
                    f"{side}|{stat}|{name}",
                    "ceiling",
                    e["ceiling"],
                    row.get("ceiling_lo"),
                    row.get("ceiling_hi"),
                    "secondary",
                )
            nbar = M.groupby(["pid", "season"]).n.sum().mean()
            for name in ("cluster", "balanced"):
                stab.append(
                    dict(
                        side=side,
                        statistic=stat,
                        estimator=name,
                        mean_balls=nbar,
                        reliability=est[name]["reliability"],
                        half_reliability_balls=half_reliability_point(est[name]["reliability"], nbar),
                    )
                )
            print(side, stat, {k: round(v["ceiling"], 3) for k, v in est.items()}, flush=True)
    for side in ("bat", "bowl"):  # minimum-ball thresholds (variants)
        for minimum in (120, 240):
            M = match_table(T, side, "xr", minimum)
            e = {k: v for k, v in all_estimates(M, reps=40).items() if k in ("balanced", "cluster")}
            for name, v in e.items():
                varlog.log(
                    "stabilisation",
                    f"variant|{side}|runs_residual|min {minimum} balls|{name}",
                    f"ceiling with at least {minimum} balls",
                    v["ceiling"],
                    status="secondary",
                )
    C = pd.DataFrame(ceil)
    C.round(4).to_csv(RESULTS / "noise_ceiling.csv", index=False)
    pd.DataFrame(stab).round(3).to_csv(RESULTS / "stabilisation.csv", index=False)
    # success rule: a ceiling is stated as a number only if the corrected estimators agree within 0.08
    runs = C[C.statistic == "runs_residual"].set_index(["side", "estimator"]).ceiling
    for side in ("bat", "bowl"):
        gap = abs(runs[side, "balanced"] - runs[side, "cluster"])
        varlog.log(
            "stabilisation",
            f"{side}|agreement",
            "|balanced - cluster| ceiling gap (rule: <= 0.08)",
            gap,
            status="primary",
            note="number may be stated" if gap <= 0.08 else "state a range",
        )
