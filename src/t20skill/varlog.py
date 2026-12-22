"""Append-only log of every variant that is run, including failures. Written by code, never by hand.

Each analysis module calls reset(analysis) once at the start of its run, then log(...) for every variant; a rerun therefore replaces
that analysis's rows rather than duplicating them, and no other analysis's rows are touched.
The 2027 forward test is not logged here: it runs once and forward/ holds all of its results."""

import pandas as pd

from .config import RESULTS

COLUMNS = ["analysis", "variant", "description", "estimate", "lo", "hi", "status", "note"]
STATUS = {"primary", "secondary", "failed", "dropped", "control"}


def _path():
    return RESULTS / "variant_log.csv"


def read():
    return pd.read_csv(_path()) if _path().exists() else pd.DataFrame(columns=COLUMNS)


def reset(analysis):
    RESULTS.mkdir(parents=True, exist_ok=True)
    old = read()
    old[old.analysis != analysis].to_csv(_path(), index=False)


def log(analysis, variant, description, estimate=None, lo=None, hi=None, status="secondary", note=""):
    assert status in STATUS, status
    RESULTS.mkdir(parents=True, exist_ok=True)
    row = pd.DataFrame(
        [
            dict(
                analysis=analysis,
                variant=variant,
                description=description,
                estimate=estimate,
                lo=lo,
                hi=hi,
                status=status,
                note=note,
            )
        ]
    )
    row.to_csv(_path(), mode="a", header=not _path().exists() or _path().stat().st_size == 0, index=False)
