"""Player effects: one crossed ridge regression of context residuals on batters and bowlers.

    residual = season x phase + venue + role + batter_i - bowler_j + noise

A bowler coefficient is signed so that positive is good for the bowler. Ridge equals a Gaussian posterior mean only at
penalty = sigma^2 / tau^2; here penalties are chosen by forward-chained validation, so this is shrinkage in that spirit."""

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .config import OTHER_LEAGUE_WEIGHT, PENALTIES

VENUE_PENALTY, FIXED_PENALTY = 500.0, 1e-3


def roles(df):
    """Batting-position and bowling-phase roles, from the window's own deliveries."""
    pos = df.drop_duplicates(["match_id", "innings", "batter_pid"]).groupby("batter_pid").bat_pos.agg(["mean", "size"])
    bat = pd.Series(
        np.select([pos["size"] < 4, pos["mean"] <= 2.6, pos["mean"] <= 5.5], ["unk", "open", "mid"], "low"),
        index=pos.index,
    )
    g = df.groupby("bowler_pid")
    n, pp, death = g.size(), g.phase.apply(lambda s: (s == 0).mean()), g.phase.apply(lambda s: (s == 2).mean())
    bowl = pd.Series(np.select([n < 60, death >= 0.35, pp >= 0.40], ["unk", "death", "pp"], "mid"), index=n.index)
    return bat, bowl


def fit_effects(df, y, k, batter, bowler, half_life=None, role_effect=True):
    """df: deliveries up to season k. y: residual aligned to df.index. Returns per-player effects and counts,
    centred so that 0 is the delivery-weighted average batter or bowler."""
    df = df.assign(_y=y.reindex(df.index).values)
    df = df[df._y.notna()]
    n = len(df)
    bat_role, bowl_role = roles(df)
    if not role_effect:  # position is chosen by captains and moves with form
        bat_role = pd.Series("all", index=bat_role.index)
    w = np.ones(n) if half_life is None else 0.5 ** ((k - df.season.values) / half_life)
    multi = "league" in df.columns and (df.league != "ipl").any()
    key = df.season.astype(str) + "_" + df.phase.astype(str)
    if multi:
        w = w * np.where(df.league.values == "ipl", 1.0, OTHER_LEAGUE_WEIGHT)
        key = df.league.astype(str) + "_" + key
    terms = [key, df.venue_c, df.batter_pid.map(bat_role), df.bowler_pid.map(bowl_role), df.batter_pid, df.bowler_pid]
    coded = [pd.factorize(t, sort=True) for t in terms]
    sizes = [len(u) for _, u in coded]
    off = np.concatenate([[0], np.cumsum(sizes)])
    sign = [1, 1, 1, -1, 1, -1]
    faced = df["faced"].values.astype(float) if "faced" in df else np.ones(n)
    scale = [1.0, 1.0, faced, 1.0, faced, 1.0]  # a wide is not faced: it says nothing about the batter
    X = sp.csr_matrix(
        (
            np.concatenate([np.full(n, s) * f for s, f in zip(sign, scale)]),
            (np.tile(np.arange(n), 6), np.concatenate([c + o for (c, _), o in zip(coded, off)])),
        ),
        shape=(n, off[-1]),
    )
    penalty = np.repeat([FIXED_PENALTY, VENUE_PENALTY, FIXED_PENALTY, FIXED_PENALTY, batter, bowler], sizes)
    Xw = X.multiply(w[:, None]).tocsr()
    theta = np.linalg.solve((X.T @ Xw).toarray() + np.diag(penalty), Xw.T @ df._y.values)

    def side(player, role, role_of, name):
        (codes, ids), (_, role_ids) = coded[player], coded[role]
        est = (
            theta[off[player] : off[player + 1]]
            + theta[off[role] + pd.Index(role_ids).get_indexer(role_of.reindex(ids).values)]
        )
        est = est - np.average(est[codes], weights=w)  # season, role and phase terms share an unidentified constant
        return pd.DataFrame({f"{name}_eff": est, f"{name}_n": np.bincount(codes, minlength=len(ids))}, index=ids)

    return side(4, 2, bat_role, "bat").join(side(5, 3, bowl_role, "bowl"), how="outer")


def fit_split(df, xr, xw, k, half_life=None):
    """Runs and wicket residuals shrunk separately and summed: wickets carry far more noise per unit of skill."""
    p = PENALTIES["split"]
    runs = fit_effects(df, xr, k, p["batter_runs"], p["bowler_runs"], half_life)
    wickets = fit_effects(df, xw, k, p["batter_wickets"], p["bowler_wickets"], half_life).reindex(runs.index)
    return runs.assign(bat_eff=runs.bat_eff + wickets.bat_eff, bowl_eff=runs.bowl_eff + wickets.bowl_eff)


def player_effects(spec, d, k):
    """A spec's rating of every player as of season k. d: the as-of frame with x and xr."""
    p = PENALTIES[spec.name]
    if spec.name == "joint":
        return fit_effects(d, d.x, k, p["batter"], p["bowler"], spec.half_life)
    if spec.name == "split":
        return fit_split(d, d.xr, d.x - d.xr, k, spec.half_life)
    return fit_effects(d, d.xr, k, p["batter_runs"], p["bowler_runs"], spec.half_life, spec.role_effect)
