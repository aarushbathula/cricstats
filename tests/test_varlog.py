import pandas as pd
import pytest

from t20skill import varlog


def test_rows_accumulate_and_a_rerun_replaces_only_its_own_plan(tmp_path, monkeypatch):
    monkeypatch.setattr(varlog, "RESULTS", tmp_path)
    varlog.reset("I01")
    varlog.log("I01", "v1", "first", 0.1, 0.0, 0.2, "primary")
    varlog.log("I01", "v2", "abandoned", status="failed", note="did not converge")
    varlog.reset("I02")
    varlog.log("I02", "a", "other plan", 1.0)
    varlog.reset("I01")
    varlog.log("I01", "v1", "first, rerun", 0.1)
    d = varlog.read()
    assert sorted(d.plan) == ["I01", "I02"] and d[d.plan == "I01"].description.tolist() == ["first, rerun"]


def test_failures_are_kept_and_unknown_status_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(varlog, "RESULTS", tmp_path)
    varlog.reset("I03")
    varlog.log("I03", "x", "did not work", status="failed")
    assert varlog.read().status.tolist() == ["failed"]
    with pytest.raises(AssertionError):
        varlog.log("I03", "y", "bad", status="whatever")
