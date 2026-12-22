"""Sample sizes, a validity check (does the residual track winning?) and the noise in one season's total."""

import numpy as np
import pandas as pd

from . import asof, context
from .config import EVAL_FROM, FIRST_SEASON, JOINT, LAST_SEASON, MIN_TARGET_DELIVERIES, RESULTS
from .features import KEY
from .ingest import TEAM


def team_seasons(d, matches):
    """d: IPL deliveries with x. One row per team-season: net residual per match and win percentage."""
    m = matches.set_index("match_id")
    canon = lambda s: s.replace(TEAM)
    t1, t2 = canon(m.team1.reindex(d.match_id)).values, canon(m.team2.reindex(d.match_id)).values
    d = d.assign(bowl_team=np.where(t2 == d.bat_team.values, t1, t2))
    tot = lambda c: d.groupby(["season", "match_id", c]).x.sum().rename_axis(["season", "match_id", "team"])
    net = tot("bat_team").sub(tot("bowl_team"), fill_value=0).rename("net").reset_index()
    winner = canon(m.winner.where(m.winner.notna(), m.eliminator.where(m.result == "tie")))
    net["win"] = net.team.values == winner.reindex(net.match_id).values
    g = net.groupby(["season", "team"])
    return pd.DataFrame({"x_per_match": g.net.mean(), "win_pct": 100 * g.win.mean()})


def returning(ipl, side):
    """Of the player-seasons with enough balls to be scored, the share whose player has enough in the next season too."""
    d = ipl[ipl.faced == 1] if side == "bat" else ipl
    n = d.groupby([d[KEY[side]].rename("pid"), "season"]).size()
    kept = set(n[n >= MIN_TARGET_DELIVERIES].index)
    base = [(p, s) for p, s in kept if EVAL_FROM <= s < LAST_SEASON]
    return float(np.mean([(p, s + 1) in kept for p, s in base]))


def main():
    ipl, every, matches = asof.table("ipl"), asof.table("all_leagues"), asof.table("matches")
    other = every[every.league != "ipl"]
    by_season = []
    for s in range(FIRST_SEASON, LAST_SEASON + 1):
        d = context.frame(asof.AsOf(JOINT, s))
        by_season.append(d[d.season == s])
    d = pd.concat(by_season)
    T = team_seasons(d, matches)
    noise = []
    for _, g in d.groupby("season"):
        n = pd.concat([g.batter_pid, g.bowler_pid]).value_counts()
        noise.append(pd.DataFrame({"n": n, "sd": np.std(g.x.values) * np.sqrt(n)}))
    N = pd.concat(noise)
    rows = dict(
        ipl_matches=len(matches),
        ipl_deliveries=len(ipl),
        other_matches=len(other[["league", "match_id"]].drop_duplicates()),
        other_deliveries=len(other),
        team_seasons=len(T),
        r_x_win_pct=round(T.x_per_match.corr(T.win_pct), 4),
        noise_median_runs_all=round(N.sd.median(), 2),
        noise_median_runs_120plus=round(N[N.n >= 120].sd.median(), 2),
        **{f"return_share_{side}": round(returning(ipl[ipl.fit_ok], side), 4) for side in ("bat", "bowl")},
        last_ipl_match=str(ipl.date.max().date()),
    )
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = pd.Series(rows, name="value").rename_axis("quantity")
    out.to_csv(RESULTS / "descriptives.csv")
    print(out.to_string())
