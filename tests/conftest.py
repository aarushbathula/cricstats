"""Every test runs on the synthetic world, in a temporary directory: nothing is read from or written to the repo's data.
Tests marked `realdata` are the exception; they run only where the real files exist."""

from pathlib import Path

import pytest

import synthetic
from t20skill import asof, context

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def root(tmp_path_factory):
    r = tmp_path_factory.mktemp("world")
    synthetic.write(r)
    return r


@pytest.fixture(autouse=True)
def in_world(request, monkeypatch):
    if "realdata" in request.keywords:
        if not (REPO / "data/derived/ipl.parquet").exists():
            pytest.skip("needs the real data: python -m t20skill ingest")
        monkeypatch.chdir(REPO)
    elif "repo" not in request.fixturenames:
        monkeypatch.chdir(request.getfixturevalue("root"))
    # A clean run and a scrambled run must never share a fitted model: the residual cache is off except for real data
    monkeypatch.setattr(context, "USE_CACHE", "realdata" in request.keywords)
    asof.table.cache_clear()
    yield
    asof.table.cache_clear()


@pytest.fixture
def repo(monkeypatch):
    monkeypatch.chdir(REPO)
    return REPO
