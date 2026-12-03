# PLAN_I34: within-innings dependence between balls

Status: exploratory. Written 2026-12-01 before corrected results exist. Inherits [PLAN_COMMON](PLAN_COMMON.md).

**Seen already.** Nothing about serial dependence. Only the power calculation (null SD of the lag-1 autocorrelation 0.0021 in the IPL).

**Question.** After accounting for the match state, the batter's skill and how many balls they have faced, does the outcome of one ball predict the next?

**Mechanism.** A batter who has just hit a boundary may be more confident (hot hand) or may take more risk; a batter early in an innings is "not yet set". Naive tests on short sequences are biased (Miller and Sanjurjo 2018, *Econometrica*), so the null is built by permuting within the innings.

**Sample.** Balls faced by each batter within an innings (legal deliveries, innings with ≥ 6 balls), eight leagues, CP residuals; skill from effects fitted before the season.

**Metrics.** Residual *e* = per-ball runs residual minus a fitted function of (state, balls faced in innings, as-of batter effect). Lag-1 autocorrelation ρ₁ of *e* within a batter-innings, pooled.

**Baseline.** The deterministic "settling-in" curve (mean residual by balls faced), included in *e*.

**Primary hypotheses.** H1: ρ₁ ≠ 0 for the runs residual. H2: ρ₁ ≠ 0 for the boundary indicator residual. H3: ρ₁ ≠ 0 for the dismissal-hazard residual (after the previous ball was a dot).

**Success rule.** A hypothesis is supported if the permutation *p* < 0.05/3 (Holm) **and** |ρ₁| ≥ 0.006 (the minimum detectable effect). **Failure rule.** Otherwise "no detectable dependence", reported with the interval so that effects larger than 0.006 are excluded. A null is an acceptable result.

**Variants (logged).** Lags 2 and 3; balls faced strata (1–6, 7–15, 16+); leagues separately; innings 1 versus 2; previous ball boundary versus dot as a regressor; excluding the first three balls.

**Controls.** Shuffle balls across a batter's innings (destroys within-innings order, keeps the batter); shuffle across batters; a simulated innings with independent balls and the same state mix must give ρ₁ ≈ 0 under the permutation null (checks the bias handling).

**Multiplicity.** Family of three, Holm.

**Prospective.** The 2027 data of all leagues; the same rule.

**Code / outputs.** `src/t20skill/dependence.py`, `results/v2/dependence.csv`.
