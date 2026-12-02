"""Documents cannot drift from the tables they quote, and their prose cannot contradict the numbers.

README.md and the other documents with a .tmpl twin are rendered from the template; every number in a template is a {{key}} filled
from results/v2, so a swapped or hand-pasted number is impossible and a changed table changes the document. The guards at the
bottom pin the qualitative claims the prose makes (a null is still a null, an interval still spans zero)."""
import re

import pytest

from t20skill import readme

DOCS = ["README.md", "docs/method.md", "docs/research_log.md", "docs/audit/AUDIT.md", "docs/audit/IDEAS.md", "docs/audit/BEFORE_AFTER.md"]
ALLOWED = {"3.9"}


@pytest.fixture
def vals(repo):
    return {**readme.values(), **readme.tables()}


@pytest.mark.parametrize("doc", DOCS)
def test_links_resolve(repo, doc):
    f = repo / doc
    if not f.exists():
        pytest.skip("not present")
    bad = [u for u in re.findall(r"\]\(([^)#\s]+)", f.read_text()) if not u.startswith("http") and not (f.parent / u).exists()]
    assert not bad


def test_every_template_renders_to_the_committed_document(repo, vals):
    ts = readme.templates()
    assert ts, "no templates found"
    for t in ts:
        assert readme.render(t.read_text(), vals) == t.with_suffix("").read_text(), f"{t.with_suffix('')} is stale: run python -m t20skill readme"


def test_templates_contain_no_hand_written_decimals(repo):
    """README and the research log state results only through placeholders. DEFEND_IT is a study guide whose decimals are constants and
    illustrations (a margin, a simulation's bias); its result numbers are placeholders too, which a reviewer must check by reading."""
    for t in readme.templates():
        if t.name.startswith("DEFEND_IT"):
            continue
        text = re.sub(r"```.*?```|`[^`]*`|\{\{.*?\}\}|\]\([^)]*\)|https?://\S+", "", t.read_text(), flags=re.S)
        found = [x for x in re.findall(r"(?<![\w.])\d+\.\d+(?![\w.])", text) if x not in ALLOWED]
        assert not found, (str(t), found)


def test_an_undefined_key_is_an_error():
    with pytest.raises(KeyError):
        readme.render("{{no_such_number}}", {})


# ---- the prose must not contradict the numbers ---------------------------------------------------------------------------

def test_repeatability_claims(vals):
    assert vals["fair_bat_runs_label"] == "equivalent" and vals["fair_bowl_runs_label"] == "worse"
    assert vals["fair_bat_full_label"] == vals["fair_bowl_full_label"] == "equivalent"
    assert vals["ipl_season_sr"] < vals["ipl_pooled_sr"] - 0.05                         # drift inflated the raw comparator


def test_forecast_claims(vals):
    for s in ("bat", "bowl"):
        for m in ("linear_blend", "drift"):
            assert vals[f"marcel_{m}_{s}_lo"] < 0 < vals[f"marcel_{m}_{s}_hi"] or vals[f"marcel_{m}_{s}_diff"] < vals["useful"]
        assert vals[f"fc_full_blend_{s}"] < vals[f"fc_runs_blend_{s}"]
    assert vals["wk_bat_lo"] > 0 and vals["wk_bowl_lo"] < 0 < vals["wk_bowl_hi"]


def test_drift_and_calibration_claims(vals):
    assert vals["q_bat_p"] < 0.05 and vals["q_bowl_p"] < 0.05 and vals["q_bat"] > vals["q_bowl"] > 0
    assert vals["cov80_bat"] < 0.80 and vals["cov80_bowl"] < 0.80


def test_null_claims(vals):
    assert vals["toss_p"] > 0.05 and vals["toss_sigma"] < 0.2
    assert vals["dis_h2_hi"] < 0 and vals["dis_h1"] > 0
    assert abs(vals["dep_runs"]) < vals["mde"] and vals["intent_r"] > vals["ability_r"]
    assert vals["rv_first"] > 0.01 and vals["rv_chase"] < 0                              # the wicket value's cost and benefit, as stated
