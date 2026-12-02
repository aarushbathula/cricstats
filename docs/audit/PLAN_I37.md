# PLAN_I37: stabilisation table and noise ceiling (scaffold)

Status: exploratory scaffold. Written 2026-12-01 before corrected results exist. Inherits [PLAN_COMMON](PLAN_COMMON.md).

**Seen already.** The audit saw the published ceilings (0.573 and 0.401) and that odd/even is one arbitrary split.

**Question.** How many balls does a statistic need before half its variance is signal, and what is the ceiling on a one-season forecast correlation?

**Mechanism.** A season mean = skill + match-level noise + ball-level noise. Reliability of a sample of *n* balls over *m* matches is σ²_b / (σ²_b + σ²_match/m + σ²_ball/n). Treating balls as independent overstates reliability; splitting by match handles it only if halves are equal.

**Sample.** Player-seasons with at least 60 balls in the target season, 2017–2026, eight leagues and IPL separately. Statistics: runs residual per ball, strike rate, economy, boundary rate, dot rate, wicket rate, bowled-or-lbw rate (batting and bowling).

**Estimators compared.** (1) odd/even by match (published); (2) mean over 400 random match splits; (3) random splits corrected for unequal halves; (4) match-cluster variance components; (5) delete-one-match jackknife. All demeaned within side × season.

**Baseline.** Estimator 1 (the published one).

**Success rule (statement of a ceiling).** A ceiling is stated as a number only if estimators 3 and 4 agree within 0.08; otherwise it is stated as the range spanned by 2–5. **Success rule (tests).** In planted-truth simulations with known reliability (match structure from real data, no within-season form), estimators 3 and 4 have bias within ±0.03; the published estimator's known downward bias (−0.07 to −0.09 batting) is reproduced. **Failure.** Either condition fails: the ceiling is reported as a range with the caveat that persistent within-season form would lower it, and the simulation failure is logged.

**Variants.** Minimum balls 60/120/240; IPL only versus eight leagues; runs residual versus raw runs; with and without the wicket term.

**Multiplicity.** Descriptive; no family. Every estimator × statistic is reported.

**Controls.** Planted-truth simulation (positive control); a null player set with shuffled labels (reliability ≈ 0); form-shock simulation showing all estimators too high (negative control for the caveat).

**Prospective.** Recompute the table on the 2027 data when available; stabilisation points should move by less than their intervals.

**Code / outputs.** `src/t20skill/stabilisation.py`; `results/v2/stabilisation.csv`, `results/v2/noise_ceiling.csv`.
