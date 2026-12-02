# PLAN_I05: intent versus ability

Status: exploratory, and **underpowered as a forecasting test** (the power analysis put the minimum detectable gain at about 0.07 against plausible gains of 0.01–0.03). The success rules below are therefore about measurement, not forecast gain. Written 2026-12-01 before corrected results exist. Inherits [PLAN_COMMON](PLAN_COMMON.md).

**Seen already.** The audit saw that the runs forecast correlates −0.16 with the later wicket component for batters, and none for bowlers. Nothing about the two-factor structure.

**Question.** Can a player's season output be split into *ability* (value per ball) and *intent* (where on the runs/dismissal frontier they stand), with each measured reliably?

**Mechanism.** A batter who attacks more scores more runs and gets out more, so a one-number rating mixes skill with a choice shaped by role and state. Writing *R* for the runs part and *K* for the wicket part (positive means fewer dismissals than expected), define **ability A = R + K** and **intent I = R − K** (more runs, more dismissals: higher *I*). Both use CP's V.

**Sample.** Forecast sample for batting and bowling; adjacent-season pairs with ≥ 120 balls for reliability.

**Metrics.** (1) Adjacent-season *r* of A and of I, season-demeaned (as in I01). (2) The partial correlation of the runs forecast and the wicket-component forecast, given I. (3) The paired gain in *r* on `y_full` of a model with A and I (and their lags) over the one-dimensional rating, walk-forward.

**Baseline.** The one-dimensional full rating (runs minus V × wickets).

**Primary hypotheses.** H1: I is a stable trait: adjacent-season *r* ≥ 0.25 (two-way 95% lower bound ≥ 0.15), batting. H2: conditioning on I reduces the magnitude of the forecast trade-off correlation by at least half, batting. H3 (bowling): the same two checks.

**Success rule.** H1 and H2 both hold for batting (Holm over the two). **Failure rule.** Either fails: intent is "not separable from ability at this sample". **Forecast gain (3) is reported with its interval and labelled underpowered**; by the complexity rule the two-factor model is not adopted unless the gain is ≥ 0.03 with the interval above zero.

**Variants (logged).** Weights other than ±1 (principal-axis rotation fitted walk-forward); by batting-position group; thresholds 60/120/240; with and without shrinkage.

**Controls.** Shuffled-player pairs (reliability ≈ 0); a "random rotation" of (R, K) at 45° steps (only the intent/ability pair should show the pattern).

**Multiplicity.** Family of two for batting, Holm; bowling secondary.

**Prospective.** 2027 adjacent-season pairs, all leagues.

**Code / outputs.** `src/t20skill/intent.py`, `results/v2/intent.csv`.
