"""Intent versus ability. UNDERPOWERED as a forecasting test (minimum detectable gain about 0.07); the rules are about measurement.

R = the runs part and K = the wicket part of a player's value per ball (positive is good for them; K positive = fewer dismissals than
expected). ability A = R + K (their value per ball) and intent I = R - K (more runs bought with more dismissals: higher I). Both use the
corrected wicket value in runvalue.py.
  H1  I is a stable trait: adjacent-season r (season-centred) >= 0.25 with the two-way 95% lower bound >= 0.15, batting.
  H2  conditioning on their past intent shrinks the runs/wicket forecast trade-off (correlation of the runs forecast with the wicket
      component outcome) by at least half, batting: |partial| / |raw| <= 0.5 and the reduction's 95% lower bound > 0.
  (3) forecast gain of a model with A and I (three lags each) over the one-dimensional rating A (three lags), walk-forward OLS on
      y_full, paired two-way interval: reported, labelled underpowered, adopted only if >= 0.03 with the interval above 0.
Success: H1 and H2 both hold for batting (Holm). Bowling is secondary."""

import numpy as np
import pandas as pd

from . import marcel, repeat_fair, varlog
from .config import DERIVED, DRAWS, EVAL_FROM, RESULTS
from .stats import bootstrap_two_way, holm

N0 = 400.0  # ballast for past-intent histories (fixed in the plan's spirit: Marcel's value)


def components(P):
    """Add wicket part, ability and intent to a pair frame (side-signed columns come from repeat_fair)."""
    P = P.copy()
    for x in "AB":
        P[f"wk_{x}"] = P[f"full_residual_{x}"] - P[f"runs_residual_{x}"]
        P[f"ability_{x}"] = P[f"full_residual_{x}"]
        P[f"intent_{x}"] = P[f"runs_residual_{x}"] - P[f"wk_{x}"]
    return P


def rotated(P, angle_deg):
    """The axis at `angle` in the (R, K) plane: cos(a) R + sin(a) K. 45 degrees is ability, -45 degrees is intent."""
    a = np.deg2rad(angle_deg)
    P = P.copy()
    for x in "AB":
        P[f"axis_{x}"] = np.cos(a) * P[f"runs_residual_{x}"] + np.sin(a) * (
            P[f"full_residual_{x}"] - P[f"runs_residual_{x}"]
        )
    return P


def reliability(P, name, draws=DRAWS, method="pearson"):
    Q = repeat_fair.centre(P, [name])
    f = lambda t: dict(r=t[f"{name}_A"].corr(t[f"{name}_B"], method=method))
    b = bootstrap_two_way(Q[["pid", "season", f"{name}_A", f"{name}_B"]], f, draws=draws).r
    return f(Q)["r"], float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), b.values


def history_axes(H):
    """Per (target season, side, player): ability and intent histories with Marcel weights 5/4/3 and ballast N0, per lag."""
    rows = []
    a = H.lag.map(marcel.WEIGHTS["5/4/3"]).fillna(0.0)
    G = H.assign(a=a)
    for lag, g in G.groupby("lag"):
        if lag > 3:
            continue
        g = g.assign(R=g.xr, K=g.wk, wt=g.w)
        rows.append(
            pd.DataFrame(
                {
                    "tgt": g.tgt,
                    "side": g.side,
                    "pid": g.pid,
                    "lag": lag,
                    "ability": (g.R + g.K) / (g.wt + N0),
                    "intent": (g.R - g.K) / (g.wt + N0),
                }
            )
        )
    L = pd.concat(rows)
    W = L.pivot_table(index=["tgt", "side", "pid"], columns="lag", values=["ability", "intent"], fill_value=0.0)
    W.columns = [f"{a}_lag{l}" for a, l in W.columns]
    return W.reset_index().rename(columns={"tgt": "season"})


def tradeoff(E, hist, draws=DRAWS):
    """H2 on batting rows E (needs runs forecast column `runs_fc`, outcome y_wk) with the player's past intent."""
    M = E.merge(
        hist[["season", "side", "pid", "intent_lag1", "intent_lag2", "intent_lag3"]],
        on=["season", "side", "pid"],
        how="left",
    ).fillna(0.0)
    M["past_intent"] = M.intent_lag1 * 5 + M.intent_lag2 * 4 + M.intent_lag3 * 3

    def stat(t):
        raw = t.runs_fc.corr(t.y_wk)
        res = lambda c: t[c] - np.polyval(np.polyfit(t.past_intent, t[c], 1), t.past_intent)
        part = res("runs_fc").corr(res("y_wk"))
        return dict(raw=raw, partial=part, reduction=(abs(raw) - abs(part)) / abs(raw) if raw != 0 else np.nan)

    b = bootstrap_two_way(M[["pid", "season", "runs_fc", "y_wk", "past_intent"]], stat, draws=draws)
    return stat(M), b


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    varlog.reset("intent")
    P = components(
        pd.read_parquet(DERIVED / "repeat_pairs.parquet")
        if (DERIVED / "repeat_pairs.parquet").exists()
        else repeat_fair.build_pairs(1)
    )
    rows = []
    for side in ("bat", "bowl"):
        for label, Q in (("all leagues", P[P.side == side]), ("IPL", P[(P.side == side) & (P.league == "ipl")])):
            for name in ("ability", "intent"):
                r, lo, hi, draws_ = reliability(Q, name)
                if side == "bat" and label == "all leagues" and name == "intent":
                    h1_draws = draws_
                rows.append(dict(side=side, sample=label, axis=name, r=r, lo=lo, hi=hi, pairs=len(Q)))
                varlog.log(
                    "intent",
                    f"reliability|{side}|{label}|{name}",
                    f"adjacent-season r of {name}",
                    r,
                    lo,
                    hi,
                    "primary" if (side == "bat" and label == "all leagues" and name == "intent") else "secondary",
                )
    # rotation control: reliability of the axis at each angle (batting)
    Q = P[P.side == "bat"]
    for ang in range(-90, 91, 15):
        r, lo, hi, _ = reliability(rotated(Q, ang), "axis", draws=200)
        rows.append(dict(side="bat", sample="rotation", axis=f"{ang} deg", r=r, lo=lo, hi=hi, pairs=len(Q)))
        varlog.log(
            "intent",
            f"control|rotation {ang}",
            "reliability of the axis at this angle in the (runs, wicket) plane",
            r,
            lo,
            hi,
            "control",
        )
    rng = np.random.default_rng(0)
    S = Q.copy()
    for x in "AB":
        S[f"intent_{x}"] = rng.permutation(S[f"intent_{x}"].values)
    r, lo, hi, _ = reliability(S, "intent", draws=200)
    varlog.log(
        "intent", "control|shuffled players", "intent with players shuffled between samples", r, lo, hi, "control"
    )
    R = pd.DataFrame(rows)
    R.round(4).to_csv(RESULTS / "intent.csv", index=False)
    # H2 and the forecast gain use the forecast rows
    E = pd.read_parquet(DERIVED / "forecast_rows.parquet")
    H = marcel.history_sums()
    hist = history_axes(H)
    h1 = R[(R.side == "bat") & (R["sample"] == "all leagues") & (R.axis == "intent")].iloc[0]
    out = {"H1_r": h1.r, "H1_lo": h1.lo, "H1_holds": bool(h1.r >= 0.25 and h1.lo >= 0.15)}
    e = E[E.side == "bat"].reset_index(drop=True)
    e["runs_fc"] = e.ss_mean
    pt, b = tradeoff(e, hist)
    out.update(
        raw_tradeoff=pt["raw"],
        partial=pt["partial"],
        reduction=pt["reduction"],
        reduction_lo=float(np.nanpercentile(b.reduction, 2.5)),
        reduction_hi=float(np.nanpercentile(b.reduction, 97.5)),
    )
    out["H2_holds"] = bool(abs(pt["partial"]) <= 0.5 * abs(pt["raw"]) and out["reduction_lo"] > 0)
    p_h1 = float(
        (h1_draws <= 0.15).mean() + 1 / (len(h1_draws) + 1)
    )  # H0: the reliability's lower bound criterion (0.15) is not met
    p_h2 = float((b.reduction.dropna() <= 0).mean() + 1 / (len(b) + 1))  # H0: no reduction
    (out["p_holm_h1"], out["p_holm_h2"]), _ = holm([p_h1, p_h2])
    out["success"] = bool(out["H1_holds"] and out["H2_holds"] and out["p_holm_h1"] < 0.05 and out["p_holm_h2"] < 0.05)
    pd.Series(out).to_csv(RESULTS / "intent_hypotheses.csv", header=["value"])
    for k in ("H1_holds", "H2_holds", "success"):
        varlog.log(
            "intent",
            f"primary|{k}",
            "pre-specified rule",
            float(out[k]),
            status="primary",
            note=str({kk: out[kk] for kk in out if kk not in ("H1_holds", "H2_holds", "success")}),
        )
    print(pd.Series(out).to_string())
