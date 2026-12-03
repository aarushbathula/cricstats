"""Golden tests for the ingest rules. Expected values are computed by hand in each test."""

import numpy as np
import pandas as pd
import pytest

from fixtures import build, d, full_innings, inn, match
from t20skill import ingest


def rows(*innings, **kw):
    b, m = build(match(list(innings), **kw))
    return b.reset_index(drop=True), m


def test_legal_faced_and_charged_runs():
    """No-ball: illegal but faced, charged to the bowler. Wide: illegal, not faced, charged. Bye: legal, faced, not charged."""
    b, _ = rows(
        inn("Team A", [d(r=4), d(r=1, ex={"noballs": 1}), d(ex={"wides": 2}), d(ex={"byes": 2}), d(r=0)]),
        inn("Team B", [d(bat="B1", bowl="A1", non="B2", r=1)]),
    )
    x = b[b.innings == 1]
    assert list(x.legal) == [1, 0, 0, 1, 1]
    assert list(x.faced) == [1, 1, 0, 1, 1]
    assert list(x.R) == [4, 2, 2, 0, 0]  # 4; 1+1 no-ball; 2 wides; byes not charged; dot
    assert list(x.balls_left) == [120, 119, 119, 119, 118]
    assert list(x.runs_before) == [0, 4, 6, 8, 10]  # team runs include byes and wides


def test_wicket_credit_and_state():
    kinds = [
        ("bowled", "A1"),
        ("lbw", "A2"),
        ("caught", "A3"),
        ("stumped", "A4"),
        ("caught and bowled", "A1"),
        ("hit wicket", "A2"),
        ("run out", "A3"),
        ("obstructing the field", "A4"),
    ]
    b, _ = rows(inn("Team A", [d(wk=[k]) for k in kinds] + [d()]), inn("Team B", [d(bat="B1", bowl="A1", non="B2")]))
    x = b[b.innings == 1]
    assert list(x.W[:8]) == [1, 1, 1, 1, 1, 1, 0, 0]  # run out and obstructing are not the bowler's
    assert list(x.wkts_before) == [0, 1, 2, 3, 4, 5, 6, 7, 8]  # but every dismissal costs the batting side a wicket


def test_retirements_are_not_wickets():
    b, _ = rows(
        inn(
            "Team A",
            [
                d(wk=[("retired hurt", "A2")]),
                d(wk=[("retired not out", "A2")]),
                d(),
                d(wk=[("retired out", "A3")]),
                d(),
            ],
        ),
        inn("Team B", [d(bat="B1", bowl="A1", non="B2")]),
    )
    x = b[b.innings == 1]
    assert list(x.wkts_before) == [0, 0, 0, 0, 1]  # only 'retired out' is a dismissal


def test_super_over_excluded_and_two_regular_innings_required():
    so = inn("Team A", [d(r=6)], super_over=True)
    b, m = rows(
        full_innings("Team A", ["A1", "A2"]), full_innings("Team B", ["B1", "B2"], target=dict(runs=121, overs=20)), so
    )
    assert set(b.innings) == {1, 2}
    b2, m2 = rows(full_innings("Team A", ["A1", "A2"]))
    assert not m2.fit_ok.iloc[0]  # a one-innings match cannot be fitted


@pytest.mark.parametrize(
    "outcome,expected",
    [
        (dict(winner="Team A", by=dict(runs=3)), True),
        (dict(result="tie", eliminator="Team A"), True),
        (dict(result="tie", method="D/L"), False),  # rain-affected tie: the old precedence let this in
        (dict(winner="Team A", method="D/L"), False),
        (dict(winner="Team A", method="VJD"), False),
        (dict(result="no result"), False),
    ],
)
def test_fit_ok_by_outcome(outcome, expected):
    _, m = rows(
        full_innings("Team A", ["A1", "A2"]),
        full_innings("Team B", ["B1", "B2"], target=dict(runs=121, overs=20)),
        outcome=outcome,
    )
    assert bool(m.fit_ok.iloc[0]) is expected


def test_shortened_chase_without_method_is_not_fitted():
    _, m = rows(
        full_innings("Team A", ["A1", "A2"]),
        full_innings("Team B", ["B1", "B2"], balls=60, target=dict(runs=80, overs=10)),
    )
    assert not m.fit_ok.iloc[0]


def test_short_first_innings_that_was_not_all_out_is_not_fitted():
    first = inn("Team A", [d(bat=["A1", "A2"][i % 2], non=["A2", "A1"][i % 2], r=1) for i in range(60)])
    _, m = rows(first, full_innings("Team B", ["B1", "B2"], balls=60, target=dict(runs=61, overs=20)))
    assert not m.fit_ok.iloc[0]


def test_all_out_first_innings_is_full_length():
    ds = [d(bat="A1", wk=[("bowled", "A1")]) for _ in range(10)]
    _, m = rows(inn("Team A", ds), full_innings("Team B", ["B1", "B2"], balls=120, target=dict(runs=1, overs=20)))
    assert m.fit_ok.iloc[0]


def test_missing_chase_target_is_derived_from_the_first_innings():
    first = full_innings("Team A", ["A1", "A2"])  # 120 runs
    second = full_innings("Team B", ["B1", "B2"], balls=10)  # no target key, chase innings
    b, m = rows(
        first, inn("Team B", [d(bat=["B1", "B2"][i % 2], bowl="A1", non=["B2", "B1"][i % 2], r=1) for i in range(10)])
    )
    x = b[b.innings == 2].reset_index(drop=True)
    assert x.need.notna().all() and x.need.iloc[0] == 121 and x.need.iloc[1] == 120


def test_penalty_runs_are_in_the_state():
    b, _ = rows(
        inn("Team A", [d(r=1), d(r=1)], penalty_runs=dict(pre=5)), inn("Team B", [d(bat="B1", bowl="A1", non="B2")])
    )
    x = b[b.innings == 1].reset_index(drop=True)
    assert list(x.runs_before) == [5, 6]


def test_batting_position_is_order_of_appearance():
    b, _ = rows(
        inn(
            "Team A", [d(bat="A1", non="A2", r=1), d(bat="A2", non="A1", wk=[("bowled", "A2")]), d(bat="A3", non="A1")]
        ),
        inn("Team B", [d(bat="B1", bowl="A1", non="B2")]),
    )
    pos = b[b.innings == 1].drop_duplicates("batter_pid").set_index("batter_pid").bat_pos
    assert [pos["a1000001"], pos["a1000002"], pos["a1000003"]] == [1, 2, 3]


def test_boundary_flag_ignores_all_run_fours():
    b, _ = rows(inn("Team A", [d(r=4), d(r=4, nb=True), d(r=6)]), inn("Team B", [d(bat="B1", bowl="A1", non="B2")]))
    assert list(b[b.innings == 1].is_boundary) == [1, 0, 1]


def test_venue_spellings_are_merged():
    assert ingest.VENUE["Zahur Ahmed Chowdhury Stadium, Chattogram"] == "Zahur Ahmed Chowdhury Stadium"
    assert ingest.VENUE.get("Zahur Ahmed Chowdhury Stadium, Chattogram") == ingest.VENUE.get(
        "Zahur Ahmed Chowdhury Stadium, Chittagong"
    )


def test_toss_and_result_are_kept():
    _, m = rows(
        full_innings("Team A", ["A1", "A2"]),
        full_innings("Team B", ["B1", "B2"], target=dict(runs=121, overs=20)),
        outcome=dict(winner="Team B", by=dict(wickets=3)),
        toss=dict(winner="Team B", decision="field"),
    )
    r = m.iloc[0]
    assert (r.toss_winner, r.toss_decision, r.winner) == ("Team B", "field", "Team B")


def test_two_people_with_one_name_stay_distinct():
    m1 = match(
        [full_innings("Team A", ["A1", "A2"]), full_innings("Team B", ["B1", "B2"], target=dict(runs=121, overs=20))],
        mid="m1",
    )
    m2 = match(
        [full_innings("Team A", ["A1", "A2"]), full_innings("Team B", ["B1", "B2"], target=dict(runs=121, overs=20))],
        mid="m2",
    )
    m2[1]["info"]["registry"]["people"] = {**m2[1]["info"]["registry"]["people"], "A1": "ffffffff"}
    b, _ = build(m1, m2)
    assert b[b.match_id == "m1"].batter_pid.iloc[0] != b[b.match_id == "m2"].batter_pid.iloc[0]
