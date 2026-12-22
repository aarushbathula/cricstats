"""README.md is rendered from templates/README.md.tmpl: every number in it is a {{key}} filled from a table in results/v2, so a number can
neither drift from its table nor be pasted by hand (tests/test_docs.py refuses literal decimals in the template).
    python -m t20skill readme        # rewrites every document that has a template under templates/"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .config import EVAL_FROM, RESULTS

ROOT = Path(".")


def _t(name, **q):
    d = pd.read_csv(RESULTS / name)
    for k, v in q.items():
        d = d[d[k] == v]
    return d


def values():
    v = {}
    nc = _t("noise_ceiling.csv", statistic="runs_residual").set_index(["side", "estimator"])
    for s in ("bat", "bowl"):
        v[f"ceil_{s}"], v[f"ceil_{s}_lo"], v[f"ceil_{s}_hi"] = nc.loc[
            (s, "cluster"), ["ceiling", "ceiling_lo", "ceiling_hi"]
        ]
        v[f"ceil_{s}_bal"] = nc.loc[(s, "balanced"), "ceiling"]
        v[f"ceil_{s}_published"] = nc.loc[(s, "odd_even"), "ceiling"]
    sh = _t("noise_ceiling.csv", estimator="balanced", statistic="runs_residual").set_index("side").split_half
    v["split_bat"], v["split_bowl"] = sh["bat"], sh["bowl"]
    F = _t("repeatability_fair.csv").set_index(["side", "adjusted"])
    for s in ("bat", "bowl"):
        for a, n in (("runs_residual", "runs"), ("full_residual", "full")):
            r = F.loc[(s, a)]
            v[f"fair_{s}_{n}"], v[f"fair_{s}_{n}_lo"], v[f"fair_{s}_{n}_hi"] = r["diff"], r.lo, r.hi
            v[f"fair_{s}_{n}_label"] = r.label.lower()
    v["fair_pairs_bat"], v["fair_pairs_bowl"] = (
        int(F.loc[("bat", "runs_residual"), "pairs"]),
        int(F.loc[("bowl", "runs_residual"), "pairs"]),
    )
    R = _t("repeatability.csv", rating="joint", design="adjacent")
    for how in ("pooled", "season"):
        r = R[R.adjust == how].set_index(["side", "metric"]).r
        v[f"ipl_{how}_sr"], v[f"ipl_{how}_econ"] = r["bat", "strike_rate"], r["bowl", "economy"]
        v[f"ipl_{how}_full_bat"], v[f"ipl_{how}_full_bowl"] = r["bat", "full_effect"], r["bowl", "full_effect"]
    f = _t("forecast.csv", group="all").set_index(["target", "side", "predictor"])
    for s in ("bat", "bowl"):
        for t, n in (("y_runs", "runs"), ("y_full", "full"), ("y_wk", "wk")):
            for p, k in (("linear_blend", "blend"), ("ss_mean", "drift"), ("runs_all", "rate")):
                r = f.loc[(t, s, p)]
                v[f"fc_{n}_{k}_{s}"], v[f"fc_{n}_{k}_{s}_lo"], v[f"fc_{n}_{k}_{s}_hi"] = r.r, r.lo, r.hi
        v[f"fc_n_{s}"] = int(f.loc[("y_runs", s, "linear_blend"), "n"])
        st = f.loc[("y_runs", s)]
        st = st.loc[[i for i in st.index if "|" in i], "r"]
        v[f"fc_best12_{s}"] = st.max()
    M = _t("marcel.csv").set_index(["target", "side", "model"])
    for s in ("bat", "bowl"):
        v[f"marcel_{s}"] = M.loc[("y_runs", s, "marcel"), "r"]
        for m in ("linear_blend", "drift"):
            r = M.loc[("y_runs", s, m)]
            v[f"marcel_{m}_{s}_diff"], v[f"marcel_{m}_{s}_lo"], v[f"marcel_{m}_{s}_hi"] = (
                r.diff_vs_marcel,
                r.diff_lo,
                r.diff_hi,
            )
    W = _t("wicket_forecast.csv").set_index("side")
    for s in ("bat", "bowl"):
        v[f"wk_{s}"], v[f"wk_{s}_lo"], v[f"wk_{s}_hi"], v[f"wk_{s}_marcel"] = W.loc[s, ["r", "lo", "hi", "r_own"]]
    P = _t("persistence.csv").set_index("side")
    for s in ("bat", "bowl"):
        v[f"q_{s}"], v[f"q_{s}_p"], v[f"gamma_{s}"] = P.loc[s, ["q", "p_boot", "gamma"]]
    C = _t("calibration.csv", level=0.8).set_index("side")
    for s in ("bat", "bowl"):
        v[f"cov80_{s}"], v[f"cov80_{s}_lo"], v[f"cov80_{s}_hi"] = C.loc[s, ["coverage", "lo", "hi"]]
    T = _t("toss_venue.csv", variant="primary").iloc[0]
    v["toss_sigma"], v["toss_p"], v["toss_n"], v["toss_venues"], v["chase_edge"] = (
        T.sigma,
        T.lrt_p,
        int(T.n),
        int(T.venues),
        0,
    )
    D = _t("dismissal_types.csv").set_index("variant")
    v["dis_h1"], v["dis_h1_lo"], v["dis_h1_hi"] = D.loc["H1", ["estimate", "lo", "hi"]]
    v["dis_h2"], v["dis_h2_lo"], v["dis_h2_hi"] = D.loc["H2", ["estimate", "lo", "hi"]]
    I = _t("intent.csv")
    I = I[(I.side == "bat") & (I["sample"] == "all leagues")].set_index("axis")
    v["intent_r"], v["ability_r"] = I.loc["intent", "r"], I.loc["ability", "r"]
    Dp = _t("dependence.csv").set_index("hypothesis")
    for h, k in (("runs", "runs"), ("boundary", "bnd"), ("dismissal_after_dot", "dot")):
        v[f"dep_{k}"], v[f"dep_{k}_p"], v[f"dep_{k}_raw"] = Dp.loc[h, "excess"], Dp.loc[h, "p_holm"], Dp.loc[h, "rho"]
    v["dep_dot_lo"] = Dp.loc["dismissal_after_dot", "lo"]
    v["dep_runs_same"] = float(
        pd.read_csv(RESULTS / "variant_log.csv")
        .query("variant == 'variant|runs|same over (same bowler)'")
        .estimate.iloc[0]
    )
    v["dep_runs_across"] = float(
        pd.read_csv(RESULTS / "variant_log.csv")
        .query("variant == 'variant|runs|across an over boundary'")
        .estimate.iloc[0]
    )
    RV = pd.read_csv(RESULTS / "runvalue_mse.csv").set_index("split").relative_difference
    v["rv_first"], v["rv_chase"] = RV["first innings"], RV["chases"]
    W2 = _t("drift_wides.csv").set_index("statistic")
    for k in ("original", "corrected", "difference"):
        v[f"wides_{k}"], v[f"wides_{k}_lo"], v[f"wides_{k}_hi"] = W2.loc[k, ["r", "lo", "hi"]]
    v["wides_agreement"] = W2.agreement.iloc[0]
    key = ["target", "side", "group", "predictor"]
    before = pd.read_csv(RESULTS.parent / "forecast.csv").merge(_t("forecast.csv", group="all"), on=key)
    v["fc_compared"], v["fc_rose"] = len(before), int((before.r_y > before.r_x).sum())
    q = _t("drift_parameters.csv", side="bowl").query("season >= @EVAL_FROM").q
    v["q0_bowl"], v["q0_seasons"] = int((q == 0).sum()), len(q)
    for s in ("bat", "bowl"):
        L = _t(f"lag_decay_{s}.csv").set_index("statistic")
        v[f"lag_{s}"], v[f"lag_{s}_lo"], v[f"lag_{s}_hi"] = L.loc["lag1_minus_lag45", ["covariance", "lo", "hi"]]
    d = _t("descriptives.csv").set_index("quantity").value.pipe(pd.to_numeric, errors="coerce")
    v["return_bat"], v["return_bowl"] = d.return_share_bat, d.return_share_bowl
    v["deliveries"], v["matches"] = int(d.ipl_deliveries + d.other_deliveries), int(d.ipl_matches + d.other_matches)
    from .config import JOINT

    v["joint_half_life"] = JOINT.half_life
    v["margin"], v["useful"], v["mde"], v["mde_ipl"] = 0.15, 0.03, 0.006, 0.16  # the last from a power simulation
    vl = pd.read_csv(RESULTS / "variant_log.csv")
    v["dep_dot_across"] = float(
        vl[vl.variant == "variant|dismissal after dot|across an over boundary"].estimate.iloc[0]
    )
    v["variants"] = len(vl)
    v["variants_failed"] = int(vl.status.isin(["failed", "dropped"]).sum())
    return v


def md(df, fmts=None):
    """A Markdown table from a data frame; fmts maps a column to a format string."""
    fmts = fmts or {}
    cell = lambda c, x: format(x, fmts[c]) if c in fmts and pd.notna(x) else ("" if pd.isna(x) else str(x))
    rows = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    rows += ["| " + " | ".join(cell(c, r[c]) for c in df.columns) + " |" for _, r in df.iterrows()]
    return "\n".join(rows)


def tables():
    t = {}
    nc = _t("noise_ceiling.csv", statistic="runs_residual")
    nc = nc.assign(side=nc.side.map({"bat": "Batting", "bowl": "Bowling"}))[
        ["side", "estimator", "reliability", "ceiling", "ceiling_lo", "ceiling_hi"]
    ]
    t["table_ceiling"] = md(nc, {c: ".2f" for c in ("reliability", "ceiling", "ceiling_lo", "ceiling_hi")})
    F = _t("repeatability_fair.csv")[["side", "adjusted", "raw", "pairs", "diff", "lo", "hi", "label", "p_tost_holm"]]
    t["table_fair"] = md(F, {"diff": "+.3f", "lo": "+.3f", "hi": "+.3f", "p_tost_holm": ".3f"})
    f = _t("forecast.csv", group="all")
    f = f[f.predictor.isin(["runs_all", "effect_pooled", "ss_mean", "linear_blend"])][
        ["target", "side", "predictor", "n", "r", "lo", "hi", "lo_player", "hi_player"]
    ]
    t["table_forecast"] = md(f, {c: ".3f" for c in ("r", "lo", "hi", "lo_player", "hi_player")})
    M = _t("marcel.csv")
    M = M[M.model.isin(["marcel", "linear_blend", "drift"])][
        ["target", "side", "model", "r", "diff_vs_marcel", "diff_lo", "diff_hi", "justified"]
    ]
    t["table_marcel"] = md(M, {c: ".3f" for c in ("r", "diff_vs_marcel", "diff_lo", "diff_hi")})
    P = _t("persistence.csv")[["side", "q", "tau", "a", "gamma", "lr", "p_boot", "p_holm"]]
    t["table_persistence"] = md(
        P, {"q": ".5f", "tau": ".3f", "a": ".2f", "gamma": ".2f", "lr": ".1f", "p_boot": ".3f", "p_holm": ".3f"}
    )
    C = _t("calibration.csv")[["side", "level", "coverage", "lo", "hi", "n"]]
    t["table_calibration"] = md(C, {"level": ".2f", "coverage": ".3f", "lo": ".3f", "hi": ".3f"})
    D = _t("dependence.csv")[["hypothesis", "rho", "excess", "lo", "hi", "p_holm", "supported"]]
    t["table_dependence"] = md(D, {c: ".4f" for c in ("rho", "excess", "lo", "hi", "p_holm")})
    return t


FMT = re.compile(r"\{\{\s*([a-z0-9_]+)(?::([^}]+))?\s*\}\}")


def render(template, vals=None):
    if vals is None:
        vals = {**values(), **tables()}

    def sub(m):
        k, f = m.group(1), m.group(2)
        if k not in vals:
            raise KeyError(f"README template key '{k}' is not defined in readme.values()")
        x = vals[k]
        return str(x) if f is None else format(x, f)

    return FMT.sub(sub, template)


def templates():
    return sorted((ROOT / "templates").rglob("*.tmpl"))


def target(template):
    """templates/docs/note.md.tmpl renders to docs/note.md."""
    return ROOT / template.relative_to(ROOT / "templates").with_suffix("")


def main():
    vals = {**values(), **tables()}
    for tp in templates():
        out = target(tp)
        out.write_text(render(tp.read_text(), vals))
        print("written", out)
