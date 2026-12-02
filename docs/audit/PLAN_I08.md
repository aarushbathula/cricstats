# PLAN_I08: toss, venue and captain decisions

Status: exploratory. Written 2026-12-01 before any toss or result has been analysed. Inherits [PLAN_COMMON](PLAN_COMMON.md).

**Seen already.** Nothing: no toss, decision or result statistic has been computed by anyone on this project. Only match counts by venue (IPL: 22 venues with ≥ 10 matches; all leagues: 113).

**Question.** Does the advantage of batting second differ by venue beyond sampling noise, and do captains' toss decisions follow it?

**Mechanism.** Dew, pitch wear and boundary size make chasing easier or harder at some grounds. If captains optimise, toss winners should choose to field where chasing wins more. (Romer 2006 and Kovash–Levitt 2009 ask the same of NFL and MLB decisions.) A captain's choice is not randomised and may reflect conditions I cannot observe, so deviations are not proof of error.

**Sample.** All matches in the eight leagues with a decisive result (no ties, no-results, no D/L), 2008–2026, with toss winner, decision and venue (needs ingest of the toss field).

**Metrics.** *chase win* = 1 if the team batting second won.

**Primary hypotheses.**
- **H1 (heterogeneity).** A random-effects logistic model of *chase win* on league plus a venue random intercept: venue SD σ_v ≥ 0.20 logit, boundary-corrected likelihood-ratio *p* < 0.05, venues with ≥ 15 matches.
- **H2 (tracking).** For each match, a venue's chase advantage from all *other* seasons (empirical Bayes shrunk, leave-one-season-out); across matches, logistic regression of *toss winner chose to field* on that advantage has a positive slope with a player-free two-way (venue × season) bootstrap interval excluding 0.
- **H3 (value).** The mean win-probability gain of toss winners who follow the sign of the venue advantage rather than their actual choice is ≥ 1 percentage point, with the interval excluding 0 (estimated by the same model; reported even if H2 fails).

**Baselines.** League-only model (no venue); coin-flip decision; "always field".

**Success rule.** H1 and H2 both hold (Holm over three). **Failure rule.** H1 fails: "no detectable venue effect"; H1 holds and H2 fails: "venues differ but choices do not follow them (or follow unobserved cues)". H3 is reported either way.

**Variants (logged).** Minimum matches per venue 10/15/20; leagues separately; first-half versus second-half of the sample; excluding the IPL; adding season fixed effects.

**Controls.** Permute venue labels (null σ_v); placebo: relate the choice to the advantage of the *next* match's venue; a negative-control outcome (toss winner's win rate, which should be ≈ 0.5 after adjusting for the decision).

**Multiplicity.** Three primary, Holm.

**Prospective.** The 2027 season of every league; H2 and H3 re-estimated with the pre-registered advantage table frozen on the day of registration.

**Code / outputs.** `src/t20skill/toss.py`, `results/v2/toss_venue.csv`.
