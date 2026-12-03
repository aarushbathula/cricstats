"""Append-only log of every variant that is run, including failures (PLAN_COMMON). Written by code, never by hand.

Each plan's module calls reset(plan) once at the start of its run, then log(...) for every variant; a rerun therefore replaces
that plan's rows rather than duplicating them, and no other plan's rows are touched."""

import pandas as pd

from .config import RESULTS

COLUMNS = ["plan", "variant", "description", "estimate", "lo", "hi", "status", "note"]
STATUS = {"primary", "secondary", "failed", "dropped", "control"}


def _path():
    return RESULTS / "variant_log.csv"


def read():
    return pd.read_csv(_path()) if _path().exists() else pd.DataFrame(columns=COLUMNS)


def reset(plan):
    RESULTS.mkdir(parents=True, exist_ok=True)
    old = read()
    old[old.plan != plan].to_csv(_path(), index=False)


def log(plan, variant, description, estimate=None, lo=None, hi=None, status="secondary", note=""):
    assert status in STATUS, status
    RESULTS.mkdir(parents=True, exist_ok=True)
    row = pd.DataFrame(
        [
            dict(
                plan=plan,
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
