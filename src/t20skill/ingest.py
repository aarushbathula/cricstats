"""Raw Cricsheet JSON -> two delivery tables with match-state columns. Pure transformation; nothing is fitted.

Writes to data/derived: ipl.parquet, all_leagues.parquet, matches.parquet, matches_all.parquet, and source.json (which
download they came from)."""

import json
import zipfile
from hashlib import sha256

import numpy as np
import pandas as pd

from .config import CUTOFF_DAY, DERIVED, LEAGUES, RAW

VENUE = {
    "M Chinnaswamy Stadium, Bangalore": "Chinnaswamy",
    "M Chinnaswamy Stadium, Bengaluru": "Chinnaswamy",
    "Punjab Cricket Association Stadium, Mohali, Chandigarh": "PCA Mohali",
    "Punjab Cricket Association IS Bindra Stadium, Mohali, Chandigarh": "PCA Mohali",
    "Feroz Shah Kotla, Delhi": "Kotla",
    "Arun Jaitley Stadium": "Kotla",
    "Narendra Modi Stadium, Ahmedabad": "Motera",
    "Sardar Patel Stadium, Motera, Ahmedabad": "Motera",
    "Subrata Roy Sahara Stadium, Pune": "Pune MCA",
    "Maharashtra Cricket Association Stadium, Pune": "Pune MCA",
    "Zahur Ahmed Chowdhury Stadium, Chattogram": "Zahur Ahmed Chowdhury Stadium",
    "Zahur Ahmed Chowdhury Stadium, Chittagong": "Zahur Ahmed Chowdhury Stadium",
}
TEAM = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
    "Pune Warriors India": "Pune Warriors",
}
BOWLER_WICKETS = {"bowled", "caught", "lbw", "stumped", "caught and bowled", "hit wicket"}
NOT_A_WICKET = {"retired hurt", "retired not out"}  # the batter may return; the batting side loses nothing
FULL_BALLS = 120
KEEP = [
    "match_id",
    "date",
    "season",
    "venue_c",
    "fit_ok",
    "innings",
    "is_boundary",
    "bat_team",
    "over",
    "ball_idx",
    "batter_pid",
    "bowler_pid",
    "non_striker_pid",
    "legal",
    "faced",
    "balls_left",
    "legal_before",
    "runs_before",
    "wkts_before",
    "rem_runs",
    "is_chase",
    "need",
    "rrr",
    "crr",
    "ball_in_over",
    "phase",
    "R",
    "W",
    "runs_bat",
    "bat_pos",
    "bat_won",
    "out_pid",
    "out_kind",
]


def read_folder(path):
    for f in sorted(path.glob("*.json")):
        yield f.stem, json.loads(f.read_text())


def read_zip(path):
    z = zipfile.ZipFile(path)
    for n in sorted(z.namelist()):
        if n.endswith(".json"):
            yield n.rsplit("/", 1)[-1][:-5], json.loads(z.read(n))


def flatten(source):
    """(match_id, parsed JSON) pairs -> matches, balls, name registry."""
    matches, balls, registry = [], [], []
    for mid, d in source:
        i, out = d["info"], d["info"].get("outcome", {})
        toss = i.get("toss", {})
        matches.append(
            dict(
                match_id=mid,
                date=i["dates"][0],
                season=str(i.get("season")),
                stage=i.get("event", {}).get("stage"),  # "Final" for the last match of a season
                match_number=i.get("event", {}).get("match_number"),  # None for play-offs; a gap is a missing match
                venue=i.get("venue"),
                team1=i["teams"][0],
                team2=i["teams"][1],
                winner=out.get("winner"),
                result=out.get("result"),
                method=out.get("method"),
                eliminator=out.get("eliminator"),
                overs=i.get("overs"),
                n_innings=len(d["innings"]),
                toss_winner=toss.get("winner"),
                toss_decision=toss.get("decision"),
            )
        )
        registry += [(mid, name, pid) for name, pid in i["registry"]["people"].items()]
        for inn_no, inn in enumerate(d["innings"], 1):
            tgt, pen = inn.get("target", {}), inn.get("penalty_runs", {})
            for ov in inn.get("overs", []):
                for k, dl in enumerate(ov["deliveries"]):
                    r, ex, w = dl["runs"], dl.get("extras", {}), dl.get("wickets", [])
                    kinds = [x["kind"] for x in w]
                    first = w[0] if w else {}
                    balls.append(
                        (
                            mid,
                            inn_no,
                            inn["team"],
                            int(inn.get("super_over", False)),
                            ov["over"],
                            k,
                            dl["batter"],
                            dl["bowler"],
                            dl["non_striker"],
                            r["batter"],
                            r["total"],
                            ex.get("wides", 0),
                            ex.get("noballs", 0),
                            sum(x not in NOT_A_WICKET for x in kinds),
                            ";".join(kinds),
                            tgt.get("runs"),
                            tgt.get("overs"),
                            int(bool(r.get("non_boundary", False))),
                            pen.get("pre", 0),
                            pen.get("post", 0),
                            first.get("player_out"),
                            first.get("kind"),
                        )
                    )
    cols = [
        "match_id",
        "innings",
        "bat_team",
        "super_over",
        "over",
        "ball_idx",
        "batter",
        "bowler",
        "non_striker",
        "runs_bat",
        "runs_total",
        "wides",
        "noballs",
        "n_wkts",
        "wkt_kinds",
        "target_runs",
        "target_overs",
        "non_boundary",
        "penalty_pre",
        "penalty_post",
        "out_name",
        "out_kind",
    ]
    return (
        pd.DataFrame(matches),
        pd.DataFrame(balls, columns=cols),
        pd.DataFrame(registry, columns=["match_id", "name", "pid"]),
    )


def canonical(m, b, registry):
    """Per-delivery table with state features, for any 20-over, six-ball league."""
    m["date"] = pd.to_datetime(m["date"])
    m["season"] = m.groupby("season")["date"].transform(lambda s: s.min().year)
    m["venue_c"] = m["venue"].replace(VENUE)
    # a match is fitted only if it was decided without a rain method, has two regular innings, and was played to full length
    # (full length is settled below, once the balls are counted)
    m["winner_c"] = m.winner.where(m.winner.notna(), m.eliminator.where(m.result == "tie")).map(
        lambda x: TEAM.get(x, x)
    )
    m["decided"] = m.method.isna() & (m.result.isna() | (m.result == "tie")) & (m.n_innings >= 2)
    # names resolve per match: two different "Harmeet Singh"s exist
    key = registry.set_index(["match_id", "name"])["pid"]
    for c in ("batter", "bowler", "non_striker"):
        b[c + "_pid"] = key.reindex(pd.MultiIndex.from_arrays([b.match_id, b[c]])).values
    assert b[["batter_pid", "bowler_pid", "non_striker_pid"]].notna().all().all()
    out = key.reindex(pd.MultiIndex.from_arrays([b.match_id, b.out_name])).values  # who was dismissed, by registry id
    b["out_pid"] = np.where(b.out_name.notna(), out, None)
    b = b[b.super_over == 0].copy()
    b["bat_team"] = b.bat_team.map(lambda x: TEAM.get(x, x))
    b = b.sort_values(["match_id", "innings", "over", "ball_idx"]).reset_index(drop=True)
    b["legal"] = ((b.wides == 0) & (b.noballs == 0)).astype(np.int8)
    g = b.groupby(["match_id", "innings"], sort=False)
    b["legal_before"] = g["legal"].cumsum() - b["legal"]
    b["balls_left"] = FULL_BALLS - b["legal_before"]
    b["runs_before"] = g["runs_total"].cumsum() - b["runs_total"] + b["penalty_pre"]
    b["wkts_before"] = g["n_wkts"].cumsum() - b["n_wkts"]
    b["innings_total"] = g["runs_total"].transform("sum") + b["penalty_pre"] + b["penalty_post"]
    b["rem_runs"] = b["innings_total"] - b["runs_before"]
    b["is_chase"] = (b.innings == 2).astype(np.int8)
    # full length: the first innings used every ball or lost every wicket, and any stated target is for the full allotment
    inn_sum = (
        b.groupby(["match_id", "innings"])
        .agg(
            legal=("legal", "sum"),
            wkts=("n_wkts", "sum"),
            total=("innings_total", "first"),
            t_overs=("target_overs", "first"),
        )
        .reset_index()
    )
    first = inn_sum[inn_sum.innings == 1].set_index("match_id")
    second = inn_sum[inn_sum.innings == 2].set_index("match_id")
    full1 = ((first.legal >= FULL_BALLS) | (first.wkts >= 10)).reindex(m.match_id).fillna(False).values
    ov2 = second.t_overs.reindex(m.match_id)
    full2 = (ov2.isna() | (ov2 >= m.overs.values)).values
    m["full_length"] = full1 & full2
    m["fit_ok"] = m.decided & m.full_length
    first_total = first.total.reindex(b.match_id).values
    derived = np.where(b.innings == 2, first_total + 1, np.nan)
    stated = b["target_runs"].where(b.innings == 2).astype(float)
    b["target_runs"] = stated.fillna(pd.Series(derived, index=b.index))
    b["need"] = b["target_runs"].where(b.innings == 2) - b["runs_before"]
    b["rrr"] = (b["need"] / b["balls_left"].clip(lower=1) * 6).clip(upper=36)
    b["crr"] = np.where(b.legal_before > 0, b.runs_before / b.legal_before.clip(lower=1) * 6, np.nan)
    b["ball_in_over"] = b.groupby(["match_id", "innings", "over"], sort=False)["legal"].cumsum() - b["legal"]
    b["phase"] = np.select([b.over < 6, b.over < 15], [0, 1], 2).astype(np.int8)  # powerplay, middle, death
    b["R"] = (b.runs_bat + b.wides + b.noballs).astype(float)  # runs charged to the bowler
    b["W"] = (
        b.wkt_kinds.fillna("").map(lambda s: int(any(k in BOWLER_WICKETS for k in s.split(";") if k))).astype(np.int8)
    )
    # batting position = order of first appearance at either end
    seen = pd.concat(
        [
            b[["match_id", "innings"]].assign(pid=b.batter_pid, t=np.arange(len(b)) * 2),
            b[["match_id", "innings"]].assign(pid=b.non_striker_pid, t=np.arange(len(b)) * 2 + 1),
        ]
    )
    first = seen.sort_values("t").drop_duplicates(["match_id", "innings", "pid"])
    first["bat_pos"] = first.groupby(["match_id", "innings"]).cumcount() + 1
    b = b.merge(
        first[["match_id", "innings", "pid", "bat_pos"]].rename(columns={"pid": "batter_pid"}),
        on=["match_id", "innings", "batter_pid"],
        how="left",
    )
    b["faced"] = (b.wides == 0).astype(np.int8)
    b["is_boundary"] = ((b.runs_bat >= 4) & (b.non_boundary == 0)).astype(np.int8)
    b = b.merge(m[["match_id", "date", "season", "venue_c", "fit_ok", "winner_c"]], on="match_id")
    b["bat_won"] = (b.bat_team == b.winner_c).astype(np.int8)
    return b[KEEP], m


def cutoffs(matches):
    """First instant a forecast for each season may not see: min(cutoff day, first match)."""
    start = matches.groupby("season").date.min()
    missing = [s for s in start.index if s >= 2013 and s not in CUTOFF_DAY]
    if missing:  # a silent fallback to the first match would let post-auction matches in
        raise ValueError(f"no cutoff day (the IPL auction) in config.CUTOFF_DAY for season(s) {missing}")
    cut = {s: min(start[s], CUTOFF_DAY.get(s, start[s])) for s in start.index}
    nxt = start.index.max() + 1  # a season whose auction has been held but whose first match has not
    if nxt in CUTOFF_DAY:
        cut[nxt] = CUTOFF_DAY[nxt]
    return pd.Series(cut).sort_index()


def bucket(dates, cut):
    """The season whose window [cutoff(s), cutoff(s+1)) holds each date; one before the first season if earlier."""
    i = np.searchsorted(cut.values, dates.values, side="right") - 1
    return np.where(i >= 0, cut.index.values[np.clip(i, 0, None)], cut.index.min() - 1)


def combine(ipl, matches, others):
    """IPL plus other leagues, each other-league row labelled with the forecast window it falls in. Also returns one match table
    for every league (toss, venue, result), used by the toss and venue analysis."""
    cut = cutoffs(matches)
    assert (bucket(ipl.date, cut) == ipl.season).all(), "IPL rows must land in their own season"
    parts, mparts = [ipl.assign(league="ipl")], [matches.assign(league="ipl")]
    for lg, source in others:
        m, b, reg = flatten(source)
        assert (m.overs == 20).all()
        d, mc = canonical(m, b, reg)
        d = d.assign(league=lg, season=bucket(d.date, cut), venue_c=lg + ":" + d.venue_c.astype(str))
        parts.append(d)
        mparts.append(mc.assign(league=lg, venue_c=lg + ":" + mc.venue_c.astype(str)))
    D = pd.concat(parts, ignore_index=True)
    D["league_code"] = D.league.map({l: i for i, l in enumerate(LEAGUES)}).astype(np.int8)
    return D, pd.concat(mparts, ignore_index=True)


def write(ipl_source, others, out=DERIVED):
    out.mkdir(parents=True, exist_ok=True)
    ipl, matches = canonical(*flatten(ipl_source))
    ipl.to_parquet(out / "ipl.parquet")
    matches.to_parquet(out / "matches.parquet")
    D, M = combine(ipl, matches, others)
    D.to_parquet(out / "all_leagues.parquet")
    M.to_parquet(out / "matches_all.parquet")
    return ipl, matches, D


def fingerprint(raw):
    """SHA-256 over the IPL match files, by name and content."""
    h = sha256()
    for f in sorted((raw / "cricsheet_json").glob("*.json")):
        h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()


def record_source():
    newest = max(f.stat().st_mtime for f in (RAW / "cricsheet_json").glob("*.json"))
    source = dict(
        ipl_sha256=fingerprint(RAW),
        newest_file=str(pd.Timestamp(newest, unit="s").date()),
        ingested=pd.Timestamp.now(tz="UTC").tz_localize(None).isoformat(timespec="seconds"),
    )
    (DERIVED / "source.json").write_text(json.dumps(source, indent=2) + "\n")


def main():
    (DERIVED / "source.json").unlink(missing_ok=True)  # an interrupted run must not keep the old label
    ipl, matches, D = write(
        read_folder(RAW / "cricsheet_json"), [(lg, read_zip(RAW / f"{lg}_male_json.zip")) for lg in LEAGUES[1:]]
    )
    print(
        f"{len(matches):,} IPL matches, {len(ipl):,} IPL deliveries, {len(D):,} deliveries in {D.league.nunique()} leagues"
    )
    record_source()
