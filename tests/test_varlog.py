import pandas as pd
import pytest

from t20skill import varlog


def test_rows_accumulate_and_a_rerun_replaces_only_its_own_plan(tmp_path, monkeypatch):
    monkeypatch.setattr(varlog, "RESULTS", tmp_path)
    varlog.reset("repeatability")
    varlog.log("repeatability", "v1", "first", 0.1, 0.0, 0.2, "primary")
    varlog.log("repeatability", "v2", "abandoned", status="failed", note="did not converge")
    varlog.reset("wicket_forecast")
    varlog.log("wicket_forecast", "a", "other analysis", 1.0)
    varlog.reset("repeatability")
    varlog.log("repeatability", "v1", "first, rerun", 0.1)
    d = varlog.read()
    assert sorted(d.analysis) == ["repeatability", "wicket_forecast"] and d[
        d.analysis == "repeatability"
    ].description.tolist() == ["first, rerun"]


def test_failures_are_kept_and_unknown_status_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(varlog, "RESULTS", tmp_path)
    varlog.reset("persistence")
    varlog.log("persistence", "x", "did not work", status="failed")
    assert varlog.read().status.tolist() == ["failed"]
    with pytest.raises(AssertionError):
        varlog.log("persistence", "y", "bad", status="whatever")
