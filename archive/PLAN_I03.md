# PLAN_I03: persistence of skill with a fitted noise model

Status: exploratory. Written 2026-12-01 before corrected results exist. Inherits [PLAN_COMMON](PLAN_COMMON.md).

**Seen already.** The audit saw that the grid-based drift fit puts bowling q at 0 or 1e-4, that continuous maximum likelihood gives bowling q ≈ 0.00012 (p ≈ 0.03 under the code's noise model), and that the answer swings from p < 0.001 to p = 0.39 with the noise model.

**Question.** Does a player's skill change between seasons by more than sampling noise implies, separately for batting and bowling, once the noise model is fitted?

**Mechanism.** Local-level state space: θₜ = θₜ₋₁ + η, η ~ N(0, q). Observation noise for a player-season mean over weighted balls *n*: Var = c·s²/n^γ + σ²_m, with γ, c and the match-effect variance σ²_m fitted (the audit found noise falls more slowly than 1/n). Drift q > 0 means skill changes; q = 0 is a fixed player level.

**Sample.** Eight-league panel as in the project, cutoffs 2017–2026; both sides.

**Estimators.** (1) state-space maximum likelihood over (τ, q, c, γ, σ²_m) by continuous optimisation, not a grid; (2) model-free lag-decay table: the covariance of noise-corrected season means at lags 1–5 (variogram), player-block bootstrap; (3) information-coefficient decay: forecast *r* at horizons 1–5 seasons.

**Baselines.** The existing grid fit; a model with q fixed at 0.

**Primary hypotheses.** H1: batting q > 0. H2: bowling q > 0.

**Success rule.** A hypothesis is supported if the parametric-bootstrap *p*-value (500 draws from the fitted q = 0 model with the fitted noise) < 0.05 after Holm over the two. **Failure rule.** Otherwise "no detectable drift". Estimator 2 must not contradict: if its lag-1 minus lag-4/5 covariance difference has the opposite sign with an interval excluding 0, the claim is downgraded to "model-dependent".

**Validation.** Size: in simulations from the fitted q = 0 model with realistic heteroskedastic noise, the test rejects at most 8% of the time at nominal 5%. Power: the simulation of the audit design gives 0.77 (batting q = 3e-4) and 0.80 (bowling q = 2e-4) with a homoskedastic noise model; the real power under heteroskedastic noise is reported.

**Forecast use.** State-space mean as a predictor; complexity rule against Marcel (I33).

**Variants (logged).** Eight leagues versus IPL only; noise forms (power law, constant multiplier, with and without match effect); minimum balls 30/60; prior mean as a function of log *n* versus zero; Student-*t* innovations; tau grid versus continuous.

**Controls.** Permuted season order within player (null *p*-values should be uniform); simulation with planted q and known noise (recovered within a factor 2).

**Multiplicity.** Family of two, Holm.

**Prospective.** Re-estimate with the 2027 data; q and its interval should lie within the earlier interval.

**Code / outputs.** `src/t20skill/persistence.py`, `src/t20skill/state_space.py` (generalised), `results/v2/persistence.csv`, `results/v2/lag_decay.csv`.
