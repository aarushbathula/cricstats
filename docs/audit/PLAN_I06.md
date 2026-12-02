# PLAN_I06: dismissal types (the DIPS analogue)

Status: exploratory. Written 2026-12-01 before corrected results exist. Inherits [PLAN_COMMON](PLAN_COMMON.md).

**Seen already.** Only dismissal counts by kind in the IPL (caught 9,310; bowled 2,451; lbw 881; run out 1,185; caught and bowled 410; stumped 388). No persistence or spread by type.

**Question.** Do bowled and lbw dismissals carry more bowler-specific skill than caught dismissals, and do they forecast total wicket-taking better?

**Mechanism.** In baseball, outcomes the pitcher controls (strikeouts) persist and outcomes shared with fielders (balls in play) do not. In cricket, bowled and lbw are mostly decided between bowler and batter; caught depends also on the shot, the fielder and luck.

**Sample.** Bowler careers with ≥ 600 legal balls (137 in the IPL; more across the eight leagues), season panels for the forecast.

**Metrics.** (1) The between-bowler coefficient of variation (CV) of true rates, by method of moments for Poisson mixtures, for bowled+lbw and for caught. (2) Forecast *r* for next-season total wicket rate from the last three seasons' bowled+lbw rate versus all-wicket rate.

**Baseline.** The all-wicket rate (the project's current wicket feature).

**Primary hypotheses.** H1: CV(bowled+lbw) − CV(caught) ≥ 0.05, with the player-bootstrap 95% lower bound > 0. H2: forecast *r* gain of bowled+lbw over all-wicket rate ≥ 0.03 with the paired two-way interval above zero.

**Success rule.** H1 and H2 both hold (Holm). **Failure rule.** H1 holds and H2 does not: "type matters for skill spread but not for forecasting at this sample". H1 fails: "no detectable difference". The test has power 0.85 for CV 0.3 versus 0.2 and 1.00 for 0.4 versus 0.2; a CV gap below 0.1 may be missed and is then reported as such.

**Variants (logged).** Careers ≥ 300/600/1000 balls; IPL only versus eight leagues; adding caught-and-bowled to the controllable group; excluding stumped and run-outs; batters' dismissals by type (secondary).

**Controls.** Permutation of dismissal-type labels within bowler-season preserving counts (null CV difference ≈ 0); equal-CV simulation (size).

**Multiplicity.** Two primary, Holm.

**Prospective.** Recompute on the 2027 window; H1 sign and size within the earlier interval.

**Code / outputs.** `src/t20skill/dismissal.py`, `results/v2/dismissal_types.csv`.
