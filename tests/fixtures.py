"""Hand-built Cricsheet-style matches for golden tests: every expected value in the tests is worked out by hand."""

from t20skill import ingest

NAMES = {
    "A1": "a1000001",
    "A2": "a1000002",
    "A3": "a1000003",
    "A4": "a1000004",
    "B1": "b1000001",
    "B2": "b1000002",
    "B3": "b1000003",
    "B4": "b1000004",
}


def d(bat="A1", bowl="B1", non="A2", r=0, ex=None, wk=None, nb=False, **extra):
    """One delivery. r = batter runs; ex = extras dict; wk = list of (kind, player_out)."""
    ex = dict(ex or {})
    out = dict(
        batter=bat,
        bowler=bowl,
        non_striker=non,
        runs=dict(batter=r, extras=sum(ex.values()), total=r + sum(ex.values())),
    )
    if nb:
        out["runs"]["non_boundary"] = True
    if ex:
        out["extras"] = ex
    if wk:
        out["wickets"] = [dict(kind=k, player_out=p) for k, p in wk]
    out.update(extra)
    return out


def inn(team, deliveries, per_over=6, **kw):
    """Split a flat list of deliveries into overs by LEGAL ball count (six legal balls per over)."""
    overs, cur, legal = [], [], 0
    for x in deliveries:
        cur.append(x)
        e = x.get("extras", {})
        legal += 0 if e.get("wides") or e.get("noballs") else 1
        if legal == per_over:
            overs.append(dict(over=len(overs), deliveries=cur))
            cur, legal = [], 0
    if cur:
        overs.append(dict(over=len(overs), deliveries=cur))
    return dict(team=team, overs=overs, **kw)


def match(innings, outcome=None, date="2020-04-01", season="2020", overs=20, venue="Ground", toss=None, mid="m1"):
    return mid, dict(
        info=dict(
            dates=[date],
            season=season,
            venue=venue,
            teams=["Team A", "Team B"],
            overs=overs,
            outcome=outcome or dict(winner="Team A", by=dict(runs=1)),
            toss=toss or dict(winner="Team A", decision="bat"),
            registry=dict(people={n: p for n, p in NAMES.items()}),
        ),
        innings=innings,
    )


def build(*matches):
    """Run matches through the project's own ingest: returns (deliveries, matches)."""
    m, b, reg = ingest.flatten(list(matches))
    return ingest.canonical(m, b, reg)


def full_innings(team, bat_first_names, total_per_ball=1, balls=120, target=None, **kw):
    """A complete innings of `balls` legal singles by a rotating pair (used to make a match full length)."""
    ds = [d(bat=bat_first_names[i % 2], non=bat_first_names[(i + 1) % 2], r=total_per_ball) for i in range(balls)]
    extra = dict(target=target) if target else {}
    return inn(team, ds, **extra, **kw)
