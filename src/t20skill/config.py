"""Paths, forecast cutoffs and the three rating specifications. No behaviour depends on environment variables."""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd

RAW = Path("data/raw")
DERIVED = Path("data/derived")
RESULTS = Path("results/v2")      # corrected results; results/ holds the superseded pre-audit tables, which are never overwritten
FIGURES = Path("figures/v2")
PENALTIES = json.loads((Path(__file__).parent / "penalties.json").read_text())

LEAGUES = ["ipl", "bbl", "bpl", "cpl", "ntb", "psl", "sat", "sma"]   # The Hundred is excluded (100-ball format)
OTHER_LEAGUE_WEIGHT = 0.5                                            # weight of a non-IPL delivery, fixed in advance

# Forecasts for season s use only deliveries dated before this day (the IPL player auction, a public record), because
# other leagues are played between that day and the season. Without an entry the cutoff is the season's first match.
CUTOFF_DAY = {2013: "2013-02-03", 2014: "2014-02-12", 2015: "2015-02-16", 2016: "2016-02-06", 2017: "2017-02-20",
              2018: "2018-01-27", 2019: "2018-12-18", 2020: "2019-12-19", 2021: "2021-02-18", 2022: "2022-02-12",
              2023: "2022-12-23", 2024: "2023-12-19", 2025: "2024-11-24", 2026: "2025-12-16"}
CUTOFF_DAY = {s: pd.Timestamp(d) for s, d in CUTOFF_DAY.items()}

FIRST_SEASON, LAST_SEASON = 2008, 2026
BURN_IN_END = 2012                              # penalties are tuned on seasons up to here, then fixed
FORECAST_SEASONS = range(2014, LAST_SEASON + 1)  # target seasons with features; the first three only train
EVAL_FROM = 2017                                # first scored target season
MIN_TARGET_DELIVERIES = 60
NEWCOMER_DELIVERIES = 120                       # fewer prior IPL deliveries than this = "IPL newcomer"
SEED = 0
DRAWS = 2000                                  # bootstrap draws for every interval (PLAN_COMMON)

STATE = ["is_chase", "over", "ball_in_over", "balls_left", "wkts_before", "need", "rrr"]


@dataclass(frozen=True)
class Spec:
    """One rating: which deliveries it sees, what the context model conditions on, how effects are shrunk."""
    name: str
    multi_league: bool
    features: Tuple[str, ...]
    half_life: Optional[float]      # seasons; None = no recency weighting
    role_effect: bool               # batting-position fixed effect


# joint: original. IPL only; runs and wickets in one target; conditions on score so far (partly the batter's own doing).
JOINT = Spec("joint", False, tuple(STATE[:5] + ["runs_before"] + STATE[5:] + ["crr"]), 1.5, True)
# split: drops the batting side's own score from the context; runs and wickets shrunk separately.
SPLIT = Spec("split", False, tuple(STATE), None, True)
# pooled: split's context plus league; eight leagues; the forecast uses runs only.
POOLED = Spec("pooled", True, tuple(STATE + ["league_code"]), 3.0, False)
SPECS = {s.name: s for s in (JOINT, SPLIT, POOLED)}
