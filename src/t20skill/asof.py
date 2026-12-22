"""The only way fitted code sees data. `AsOf(spec, k)` holds deliveries up to season k and nothing dated on or after
the cutoff for season k+1; it raises if that is violated."""

from functools import lru_cache

import pandas as pd

from . import ingest
from .config import DERIVED


@lru_cache(maxsize=None)
def table(name):
    return pd.read_parquet(DERIVED / f"{name}.parquet")


def deliveries(multi_league):
    return table("all_leagues" if multi_league else "ipl")


def cutoff(season, multi_league):
    m = table("matches")
    if multi_league:
        return ingest.cutoffs(m).get(season, pd.Timestamp.max)
    start = m[m.season == season].date.min()
    return pd.Timestamp.max if pd.isna(start) else start


class AsOf:
    def __init__(self, spec, k):
        d = deliveries(spec.multi_league)
        self.spec, self.k, self.cutoff = spec, k, cutoff(k + 1, spec.multi_league)
        self.df = d[(d.season <= k) & d.fit_ok]
        assert self.df.empty or self.df.date.max() < self.cutoff, "lookahead: row on or after the cutoff"
