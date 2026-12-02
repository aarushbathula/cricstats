# PLAN_I19: calibration and uncertainty-aware ranking

Status: exploratory. Written 2026-12-01 before corrected results exist. Inherits [PLAN_COMMON](PLAN_COMMON.md).

**Seen already.** Nothing about interval coverage. The audit saw that the model's noise is understated for bowling (by a factor of about 1.3 in variance in some fits).

**Question.** Are the predictive intervals from the state-space model honest, and how many of a season's top players can be told apart from the rest?

**Mechanism.** The model implies a predictive distribution for each player-season mean: N(forecast, P + q + noise(*n*)), with *n* the target-season weight (conditioning on being selected to play). If noise is understated, intervals under-cover.

**Sample.** Forecast sample, 2017–2026, both sides.

**Metrics.** Coverage of 50%, 80% and 90% central intervals; probability integral transform (PIT) histogram; log score and continuous ranked probability score (CRPS) (Gneiting–Raftery; proper scoring); posterior rank intervals (Laird–Louis) for the top 10 and bottom 10.

**Baselines.** The uncalibrated Gaussian intervals; a constant-variance interval.

**Primary hypothesis.** The 80% interval's coverage lies in [0.75, 0.85], with the two-way 95% interval for coverage containing 0.80, for each side.

**Success rule.** Both sides satisfy it. **Failure rule.** Either does not; then a scale factor *k* on the predictive SD is estimated walk-forward (on seasons *s*−2 and *s*−1) and kept only if log score improves by ≥ 0.01 nat per observation with the paired two-way interval above zero (complexity rule).

**Descriptive output (no rule).** Share of the top 10 whose posterior rank interval excludes the bottom half.

**Variants (logged).** Gaussian versus Student-*t*(5) predictive; by target-season ball tertile; IPL versus newcomers.

**Controls.** Intervals centred on permuted forecasts (coverage must fall far below 0.80); intervals from a constant variance.

**Multiplicity.** Two sides, Holm.

**Prospective.** Coverage on the 2027 window; same rule.

**Code / outputs.** `src/t20skill/calibration.py`, `results/v2/calibration.csv`, `results/v2/rank_intervals.csv`.
