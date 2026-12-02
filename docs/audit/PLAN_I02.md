# PLAN_I02: is the wicket component forecastable?

Status: exploratory. Written 2026-12-01 before corrected results exist. Inherits [PLAN_COMMON](PLAN_COMMON.md).

**Seen already.** The audit found, on the pre-fix data, a batting wicket-component forecast *r* ≈ 0.19 [0.08, 0.28] and bowling −0.04, after the author's claim that "wickets are not forecastable" was shown to rest on a mis-described number. The claim and its size are post-hoc. The corrected V (plan I36) will change the target.

**Question.** Using only information available before the season, can a model forecast the wicket component (dismissal-related value) of a batter or bowler?

**Mechanism.** Batters differ in how much dismissal risk they take for the runs they score; bowlers differ in wicket-taking independent of economy. If these traits persist, past dismissal behaviour forecasts future dismissal value, with the runs/dismissal trade-off (r ≈ −0.16 between the runs forecast and the wicket component) as a confounder.

**Target.** `y_wk` = `y_full − y_runs`, with CP's V; season mean per delivery, signed so positive is good for the player.

**Sample.** Forecast sample (≥ 60 target-season balls, 2017–2026, both sides).

**Models.** (M0) a constant; (M1) the player's own last-three-seasons wicket component, Marcel-style (I33 form); (M2) the project's base predictors (OLS, walk-forward); (M3) M2 plus position and phase shares.

**Primary hypotheses.** H1: batting, M2 has *r* > 0. H2: bowling, M2 has *r* > 0.

**Success rule.** H counts as supported if the point estimate of *r* ≥ 0.10 **and** the two-way 95% lower bound > 0 (Holm over the two hypotheses). **Failure rule.** Otherwise "no detectable forecast". A side with *r* in (−0.05, 0.10) and an interval including 0 is reported as "not detectable", never as "zero".

**Complexity rule.** M2 over M1: must gain ≥ 0.03 in *r* with the paired interval above zero; otherwise M1 is the result.

**Variants (logged).** Thresholds 60/120/240; within-role (position and phase demeaned); raw dismissal rate as target; with granular predictors; ≥ 3 prior seasons only; IPL only.

**Controls.** (a) Permutation of the target within season (2,000 draws) for a *p*-value. (b) Placebo target: the wicket component of the *previous* season, forecast from the same predictors (should be strong, because it is in-sample history; a check on the pipeline). (c) Negative control: forecast `y_wk` with shuffled players.

**Multiplicity.** Family of two (H1, H2), Holm.

**Prospective.** The 2027 window across all leagues (about 470 batter-seasons a season; power ≈ 1.0 if *r* = 0.19, ≈ 0.7 if *r* = 0.10). Success rule unchanged.

**Code / outputs.** `src/t20skill/forecast.py` (target added), `results/v2/wicket_forecast.csv`.
