"""Builds docs/audit/BEFORE_AFTER.md: every headline number before the audit (docs/audit/before/results, produced on 2026-11-29) and after
the fixes (results/v2). Run from the repo root: PYTHONPATH=src python docs/audit/before_after.py"""
from pathlib import Path

import numpy as np
import pandas as pd

B, A = Path("docs/audit/before/results"), Path("results/v2")
rows = []


def add(group, name, before, after, note="", fmt="{:.3f}", higher_is_better=None):
    f = lambda v: "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else (fmt.format(v) if not isinstance(v, str) else v)
    d = ""
    if isinstance(before, (int, float, np.floating)) and isinstance(after, (int, float, np.floating)) and not np.isnan(before) and not np.isnan(after):
        d = f"{after - before:+,.0f}" if fmt == "{:,.0f}" else (f"{after - before:+.5f}" if fmt == "{:.5f}" else f"{after - before:+.3f}")
        if higher_is_better is not None and abs(after - before) > 0.0005:
            d += " (better)" if (after > before) == higher_is_better else " (worse)"
    rows.append((group, name, f(before), f(after), d, note))


def g(df, **kw):
    for k, v in kw.items():
        df = df[df[k] == v]
    return df


# data
add("Data", "matches used in fitting (eight leagues)", 5319, 5225, "rain ties, shortened chases and one-innings matches removed", "{:,.0f}")
add("Data", "chase balls with no target", 78457, 0, "derived from the first innings", "{:,.0f}")
add("Data", "wickets valued at 0 runs (share, 2026 cutoff)", 0.201, 0.014, "monotone resource function replaces the clipped tree model", "{:.3f}")

# noise ceiling
oc = pd.read_csv(B / "noise_ceiling.csv").set_index("side")
nc = pd.read_csv(A / "noise_ceiling.csv"); nc = nc[nc.statistic == "runs_residual"].set_index(["side", "estimator"])
for s, n in (("bat", "batting"), ("bowl", "bowling")):
    add("Noise ceiling for runs", f"{n}: split-half r, published estimator", oc.loc[s, "split_half"], nc.loc[(s, "odd_even"), "split_half"], "same estimator, corrected data")
    add("Noise ceiling for runs", f"{n}: ceiling, published estimator (odd/even)", oc.loc[s, "ceiling"], nc.loc[(s, "odd_even"), "ceiling"])
    add("Noise ceiling for runs", f"{n}: ceiling, balanced splits (new)", np.nan, nc.loc[(s, "balanced"), "ceiling"], "recovers a planted truth within 0.03; the published one runs 0.05-0.1 low")
    add("Noise ceiling for runs", f"{n}: ceiling, match-cluster variance (new)", np.nan, nc.loc[(s, "cluster"), "ceiling"], "agrees with balanced splits within 0.01")

# repeatability (joint rating, adjacent seasons)
orp = pd.read_csv(B / "repeatability.csv"); orp = orp[(orp.rating == "joint") & (orp.design == "adjacent") & (orp.adjust == "none")].set_index(["side", "metric"]).r
nrp = pd.read_csv(A / "repeatability.csv"); nrp = nrp[(nrp.rating == "joint") & (nrp.design == "adjacent")]
for side, raw, nm in (("bat", "strike_rate", "strike rate"), ("bowl", "economy", "economy")):
    p, s = nrp[(nrp.adjust == "pooled") & (nrp.side == side)].set_index("metric").r, nrp[(nrp.adjust == "season") & (nrp.side == side)].set_index("metric").r
    add("Repeatability (IPL, adjacent seasons)", f"{side}: {nm}, pooled across seasons (the flawed design)", orp[side, raw], p[raw])
    add("Repeatability (IPL, adjacent seasons)", f"{side}: {nm}, season-corrected", np.nan, s[raw], "era drift removed: the headline comparator is lower")
    add("Repeatability (IPL, adjacent seasons)", f"{side}: full rating, pooled", orp[side, "full_effect"], p["full_effect"], "also changed by the data and wicket-value fixes")
    add("Repeatability (IPL, adjacent seasons)", f"{side}: full rating, season-corrected", np.nan, s["full_effect"])
F = pd.read_csv(A / "repeatability_fair.csv")
for _, r in F.iterrows():
    add("Fair repeatability test, other leagues (I01)", f"{r.side}: {r.adjusted} minus {r.raw}", np.nan, r["diff"], f"{r.label}: interval [{r.lo:+.2f}, {r.hi:+.2f}]")

# forecast
of = pd.read_csv(B / "forecast.csv"); of = of[of.group == "all"].set_index(["target", "side", "predictor"]).r
nf = pd.read_csv(A / "forecast.csv"); nf = nf[nf.group == "all"].set_index(["target", "side", "predictor"]).r
for s, n in (("bat", "batting"), ("bowl", "bowling")):
    for t, tn in (("y_runs", "runs"), ("y_full", "runs and wickets")):
        add("Forecast correlation (IPL, within season)", f"{n}, linear blend, {tn}", of[t, s, "linear_blend"], nf[t, s, "linear_blend"], higher_is_better=True)
    add("Forecast correlation (IPL, within season)", f"{n}, drift model, runs", of["y_runs", s, "ss_mean"], nf["y_runs", s, "ss_mean"], higher_is_better=True)
    stacks_o = of["y_runs", s][[i for i in of["y_runs", s].index if "|" in i]]; stacks_n = nf["y_runs", s][[i for i in nf["y_runs", s].index if "|" in i]]
    add("Forecast correlation (IPL, within season)", f"{n}, best of twelve larger models, runs", stacks_o.max(), stacks_n.max(), "a maximum of twelve, not an estimate", higher_is_better=True)
add("Forecast correlation (IPL, within season)", "rows scored, batting and bowling", 714, float(pd.read_csv(A / "forecast.csv").query("group == 'all' and target == 'y_runs' and predictor == 'linear_blend' and side == 'bat'").n.iloc[0]), "batters now scored on balls faced", "{:,.0f}")
oa = pd.read_csv(B / "shrinkage_ablation.csv").set_index(["features", "learner", "side"]).r
na = pd.read_csv(A / "shrinkage_ablation.csv").set_index(["features", "learner", "side"]).r
for s in ("bat", "bowl"):
    for f_, l_ in (("raw", "ols"), ("shrunk", "ols"), ("raw", "forest")):
        add("Shrinkage ablation", f"{s}: {f_} rates, {l_}", oa[f_, l_, s], na[f_, l_, s], higher_is_better=True)

# drift
od = pd.read_csv(B / "drift_parameters.csv"); od = od[od.season == od.season.max()].set_index("side").q
if (A / "persistence.csv").exists():
    npd = pd.read_csv(A / "persistence.csv").set_index("side")
    for s in ("bat", "bowl"):
        add("Skill drift (yearly variance q, 2025 cutoff)", f"{s}: q", od[s], npd.loc[s, "q"], f"fitted noise; calibrated p = {npd.loc[s, 'p_boot']:.3f} (grid fit had no p-value)", "{:.5f}")

out = ["# Before and after the audit fixes\n", "Before: `docs/audit/before/results` (pre-audit, 2026-11-29). After: `results/v2` (corrected pipeline). Direction is shown only where a higher number is better.\n"]
cur = None
for grp, name, b_, a_, d_, note in rows:
    if grp != cur:
        out += [f"\n## {grp}\n", "| Number | Before | After | Change | Note |", "|---|---|---|---|---|"]
        cur = grp
    out.append(f"| {name} | {b_} | {a_} | {d_} | {note} |")
Path("docs/audit/BEFORE_AFTER.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
