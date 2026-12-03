"""A small fake cricket world, so every test runs on a clean clone.

Players with known skill play ball-by-ball matches in Cricsheet JSON form, which then go through the project's own
ingest code. Two fictional other leagues straddle the forecast cutoff. The numbers mean nothing; the dates, seasons,
windows and identifiers are realistic."""

import numpy as np
import pandas as pd

from t20skill import ingest

SEASONS = range(2008, 2020)
TEAMS = [f"Team {c}" for c in "ABCDEF"]


def pid(i):
    return f"{i:08x}"


class World:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        n = 6 * 14
        self.bat, self.bowl = self.rng.normal(0, 0.25, n + 40), self.rng.normal(0, 0.25, n + 40)
        self.squads = {t: list(range(i * 14, (i + 1) * 14)) for i, t in enumerate(TEAMS)}
        self.spare = list(range(n, n + 40))

    def innings(self, team, order, attack, target):
        rng, runs, nxt, overs = self.rng, 0, 2, []
        striker, non, out = order[0], order[1], False
        for ov in range(20):
            bowler, balls, legal = attack[ov % 5], [], 0
            while legal < 6 and not out:
                name = dict(batter=pid(striker), bowler=pid(bowler), non_striker=pid(non))
                if rng.random() < 0.03:
                    balls.append(dict(**name, runs=dict(batter=0, extras=1, total=1), extras=dict(wides=1)))
                    runs += 1
                    continue
                e = self.bat[striker] - self.bowl[bowler]
                p = np.array([0.36, 0.37, 0.07, 0.11 * np.exp(e), 0.04 * np.exp(e), 0.05 * np.exp(-e)])
                o = rng.choice(6, p=p / p.sum())
                r = [0, 1, 2, 4, 6, 0][o]
                d = dict(**name, runs=dict(batter=r, extras=0, total=r))
                if o == 5:
                    d["wickets"] = [
                        dict(
                            kind=str(rng.choice(["caught", "bowled", "run out"], p=[0.7, 0.2, 0.1])),
                            player_out=pid(striker),
                        )
                    ]
                    if nxt == 11:
                        out = True
                    else:
                        striker, nxt = order[nxt], nxt + 1
                elif r % 2:
                    striker, non = non, striker
                runs, legal = runs + r, legal + 1
                balls.append(d)
                out = out or (target is not None and runs >= target)
            overs.append(dict(over=ov, deliveries=balls))
            striker, non = non, striker
            if out:
                break
        return dict(team=team, overs=overs, **({"target": dict(runs=target, overs=20)} if target else {})), runs

    def match(self, mid, date, season, t1, t2, squads):
        rng = self.rng
        xi = {t: list(rng.choice(squads[t], 11, replace=False)) for t in (t1, t2)}
        i1, r1 = self.innings(t1, xi[t1], xi[t2][-5:], None)
        i2, r2 = self.innings(t2, xi[t2], xi[t1][-5:], r1 + 1)
        outcome = dict(winner=t2 if r2 > r1 else t1) if r1 != r2 else dict(result="tie", eliminator=t1)
        if rng.random() < 0.04:
            outcome["method"] = "D/L"
        people = {pid(p): pid(p) for t in xi for p in xi[t]}
        return mid, dict(
            info=dict(
                dates=[str(date.date())],
                season=str(season),
                venue=f"{t1} Ground",
                teams=[t1, t2],
                overs=20,
                outcome=outcome,
                players={t: [pid(p) for p in xi[t]] for t in xi},
                registry=dict(people=people),
            ),
            innings=[i1, i2],
        )


def simulate(seed=0):
    w = World(seed)
    ipl, other = [], {"bbl": [], "psl": []}
    for s in SEASONS:
        for t in TEAMS:  # squad turnover, so newcomers exist
            for j in w.rng.choice(14, 2, replace=False):
                k = w.rng.integers(len(w.spare))
                w.squads[t][j], w.spare[k] = w.spare[k], w.squads[t][j]
        fixtures = [(a, b) for a in TEAMS for b in TEAMS if a != b]
        for i, (a, b) in enumerate(fixtures):
            ipl.append(
                w.match(f"{s}{i:03d}", pd.Timestamp(f"{s}-04-05") + pd.Timedelta(days=int(1.5 * i)), s, a, b, w.squads)
            )
        if s >= 2012:  # bbl starts before the cutoff day, psl falls between it and the season
            everyone = [p for t in TEAMS for p in w.squads[t]] + w.spare
            for lg, first in (("bbl", f"{s}-12-10"), ("psl", f"{s}-03-01")):
                order = w.rng.permutation(everyone)
                sq = {f"{lg} {j}": list(order[j * 14 : (j + 1) * 14]) for j in range(4)}
                names = list(sq)
                for i in range(8):
                    a, b = w.rng.choice(4, 2, replace=False)
                    other[lg].append(
                        w.match(
                            f"{lg}{s}{i:02d}", pd.Timestamp(first) + pd.Timedelta(days=3 * i), s, names[a], names[b], sq
                        )
                    )
    return ipl, other


def write(root):
    ipl, other = simulate()
    return ingest.write(ipl, list(other.items()), root / "data/derived")
