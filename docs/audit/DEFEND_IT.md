# Defend it: derivations, hard questions, weak points and exercises

This file exists so that you can defend every line without leaning on the AI that wrote the code. Everything below is a claim to check, not a certificate. Nothing in this repository has been reviewed by a person; the reviews so far were AI subagents trying to disprove findings. The exercises at the end are the part only you can do.

## 1. Derivations

**1.1 The residual has mean zero given the state.** Let *s* be the state before a ball, μ(s) = E[R | s], π(s) = P(W = 1 | s) and V(s) a function of the state only. Then x = (R − μ(s)) − V(s)(W − π(s)) has E[x | s] = 0 for *any* such V: the first bracket has mean zero by definition of μ and the second by definition of π, and V(s) is a constant given *s*. So the choice of V changes the weight on wickets, not the bias. Link to run values: with U(s) the expected runs still to come, the change in value on a ball is T + U(s′) − U(s), and with one possible wicket this is (T − E[T | s]) − V(W − E[W | s]) where V = U(s, w) − U(s, w+1).

**1.2 The resource function.** U(b, w) = m · Z0_w · (1 − exp(−b · K_w / Z0_w)). It is zero at b = 0, has slope K_w at b = 0 and tends to Z0_w. If Z0_w and K_w do not increase with w, then U does not increase with w (for fixed b the map (Z0, K) → Z0(1 − e^(−bK/Z0)) increases in both arguments). U(b, 10) = 0, so V at nine down is the whole U(b, 9). In a chase the runs beyond the target are worthless: with Rem ~ Gamma(shape Z/φ, scale φ), E[min(Rem, n)] = Z · P(Gamma(shape Z/φ + 1, scale φ) ≤ n) + n · P(Gamma(shape Z/φ, scale φ) > n). Both are regularised incomplete gamma functions.

**1.3 Ridge as a posterior mean.** For y = Fβ + Zu + e with e ~ N(0, σ²W⁻¹), u_g ~ N(0, τ_g² I) and a flat prior on β, minus twice the log posterior times σ² is (y − Fβ − Zu)′W(y − Fβ − Zu) + Σ_g (σ²/τ_g²)‖u_g‖². Its minimiser solves (X′WX + Λ)θ = X′Wy with λ_g = σ²/τ_g². For one player with *n* observations and no other terms, û = n/(n + λ) · ȳ. The project's penalties were chosen by forward chaining, not by σ²/τ²; the likelihood-implied batting penalty on runs is about four times smaller than the one used.

**1.4 Empirical-Bayes shrinkage.** With m_i = θ_i + e_i, Var(e_i) = s²/n_i, θ_i ~ (μ, τ²), the estimator μ̂ + τ²/(τ² + s²/n_i) · (m_i − μ̂) is the posterior mean. τ² is estimated by moments: E Σ a_i (m_i − μ̂)² = Σ a_i(1 − a_i)(τ² + s²/n_i) with a_i = n_i/N. This assumes skill is unrelated to sample size, which is false (players who play more are better): shrinkage toward the ball-weighted mean mishandles fringe players.

**1.5 The Kalman likelihood with fitted noise.** For a player: P ← P + q before each season; if observed with noise R_t = a·n_t^(−γ) + b, S = P + R_t, v = y − m, log-likelihood += −½[log(2πS) + v²/S], K = P/S, m ← m + Kv, P ← (1 − K)P. With q = 0 and R = s²/n this is ordinary shrinkage with P⁻¹ = τ⁻² + Σ n_t/s². The test of q = 0 is a likelihood ratio, but its null distribution is not chi-square (q is on a boundary, and the noise model may be wrong), so it is built by simulating from the fitted q = 0 model with the fitted noise and refitting both models each time.

**1.6 Reliability, Spearman–Brown and the ceiling.** If halves are a = T + e_a and b = T + e_b with independent equal-variance noise, r = V_T / (V_T + V_e) for a half and 2r/(1 + r) = V_T / (V_T + V_e/2) for the whole. For unequal halves the Pearson correlation is attenuated by Cauchy–Schwarz, so the correction under-states reliability. A forecast F independent of the noise has cov(F, Y) = cov(F, T) ≤ sd(F) sd(T), so corr(F, Y) ≤ sd(T)/sd(Y) = √reliability. The match-cluster estimate takes the noise variance of a player-season mean from the spread of its match totals: v_i = Σ_j (S_ij − n_ij Ȳ_i)² / (1 − n_ij/N_i) / N_i², and reliability = 1 − mean v / variance of the observed means.

**1.7 Why pooling seasons flatters raw statistics.** If every player has no skill and the league mean in season *s* is c_s, then raw statistics X_s = c_s + noise have corr(X_s, X_{s+1}) = Var_s(c_s-shift) / total variance, which is large when c_s trends. A rating centred within season has no such term. Hence the comparison is made after centring each sample within league × season.

**1.8 Equivalence.** For a difference D with a bootstrap interval, "equivalent within ±δ" means the whole interval lies inside (−δ, δ). The TOST p-value is max(P*(D ≤ −δ), P*(D ≥ δ)); the Holm step-down adjusts over the four tests.

**1.9 The permutation null for serial dependence.** Shuffling residuals inside each batter-innings preserves anything common to the whole innings (a good pitch, a good batter that day), so the null mean of the lag-1 correlation is not zero. The evidence of *order* dependence is the observed value minus the null mean. A dismissal ends a sequence, so for hypotheses that involve a dismissal a shuffle makes impossible sequences and cannot be used.

**1.10 The Poisson-mixture spread estimator.** For counts X_i ~ Poisson(N_i m (1 + c ε_i)) with E ε = 0, Var ε = 1: Σ N_i (X_i/N_i − m̂)² − (k − 1) m̂ has expectation c² m² Σ N_i, so ĉ = √(excess)/m̂ is the coefficient of variation of the true multiplicative effect.

**1.11 The random-intercept logistic model.** P(chase win) = logistic(league effect + u_v), u_v ~ N(0, σ²). The likelihood of a venue's results integrates u_v out: ∫ Π_i p_i^y (1 − p_i)^(1−y) φ(u) du, done by Gauss–Hermite quadrature. Under σ = 0 the test is on a boundary, so the LR statistic follows ½χ²₀ + ½χ²₁.

## 2. Twenty-five hard questions

1. **Your earlier README said adjustment lowered repeatability. Why was that wrong?** It compared a centred rating with raw statistics pooled across seasons; league-wide drift counted as skill for the raw ones. Removing it, the IPL strike-rate correlation falls from 0.46 to 0.34 (§1.7).
2. **Does "bowling is -0.12 less repeatable" mean the rating is worse?** No. Removing stable phase and role content (death bowlers concede more, persistently) lowers repeatability even for a better measure. It would be worse only if the thing removed were skill. Against a like-for-like unadjusted rating that counts wickets, bowling is equivalent (-0.03).
3. **Why ±0.15?** The IPL's minimum detectable difference was about 0.16; I chose the margin after the IPL result and before the other-league result. At ±0.10 the other-league sample would have had power of about 0.6. It is a judgement, not a derivation.
4. **Why does the first innings fit worse with the resource function, and does it matter?** It is a rigid three-parameter-per-wicket shape; the unconstrained tree wins in-sample shape by +15% out of sample on first-innings remaining runs, and the function wins by -21% in chases because of the cap. The point of the function is the wicket value, not the level; forecasts moved by at most 0.02 when the value was swapped in the audit.
5. **What does a wicket at nine down cost?** The expected runs of the last pair, small. The old model valued it at zero, so one wicket in five was free.
6. **Why a simulated null for q rather than a chi-square?** The audit's finding: the same data gave p below 0.001 or 0.39 depending on the noise model. A boundary parameter plus a misspecified noise model breaks the chi-square result.
7. **Why are both *p*-values 0.002?** 500 simulated draws, none as extreme: the smallest p-value possible is 1/501.
8. **What is q = 0.00036 in cricket terms?** A yearly standard deviation of skill change of about 0.02 runs per ball, against a spread of skill across players of about 0.06. Small, real, and a model-dependent estimate.
9. **Is the ceiling optimistic?** Probably. It assumes skill is constant within a season. If form persists across adjacent matches, both halves share it and it counts as signal, so the true ceiling is lower. The data could not detect form of a size equal to the whole skill spread.
10. **Why did the published odd/even estimator run low?** Unequal halves attenuate Pearson's r, and one split is one draw; on simulated data with known truth it ran 0.05 to 0.1 low, while the balanced and cluster estimators were within 0.03.
11. **Why did the first within-innings permutation test of dismissals fail?** A dismissal ends the sequence; shuffling puts dismissals mid-sequence (§1.9). I replaced it with a cluster-robust regression and logged the first value as failed.
12. **What is the Miller–Sanjurjo bias and how do you handle it?** In short sequences the proportion of hits after a hit is biased downward even for independent trials. The permutation null within each innings includes that bias, so it cancels in the excess.
13. **Why did the boundary dependence disappear?** The first version did not adjust for the match state, so phase clustering looked like streakiness. With state, the excess is +0.0015.
14. **Is the +0.007 after a dot ball pressure?** Not established. It sits just above the 0.006 margin; it is +0.0043 when the bowler changes, so a shared bowler explains about half.
15. **Why a Marcel baseline?** It is the simplest honest forecast. Neither the blend nor the drift model beats it by the useful margin of 0.03; the intervals of the differences span zero.
16. **What does conditioning on ≥ 60 balls do?** It selects players who were chosen to play: range restriction. Only about three in four players with 60 balls in one season play 60 the next. Results describe players who play, not all players.
17. **Why two-way bootstrap, and what are its limits?** Seasons differ as well as players. With ten seasons the season dimension is thin, so intervals are rough.
18. **How many things did you look at?** 493 logged variants, 6 of them failures, plus about 430 earlier scores that no interval adjusts for. Everything is exploratory.
19. **Does the rating relate to winning?** Only in-sample (team net residual against win percentage, 0.74). I have not shown out-of-sample prediction of results.
20. **Why is the auction project archived?** Every primary test failed and the data lack unsold players, base prices and purses. The 2027 protocol is hashed but not public.
21. **How were the leakage tests blind?** The context model's fit was cached under a key that ignored what the fit read, so a clean and a scrambled run shared one fit. The cache is now off in those tests and seven guard tests plant real leaks and require the checks to fail.
22. **What is your evidence of no look-ahead?** Every history goes through `AsOf`; checks scramble everything after a cutoff and require identical output; guard tests prove the checks can fail; a mutation round found the suite then killed only 43% of 397 hand-written broken versions; tests written against the survivors raise that to 99% on the same set, which shows those gaps are closed but not how many new bugs it would catch (docs/audit/RESOLUTION.md).
23. **Why does the batting wicket component forecast (0.23) when its within-season reliability looks like zero?** Two reasons. The within-season estimators are biased low for a rare, heavy-tailed term (they go negative, which is infeasible). And the persistent part of the component is nearly the mirror image of the persistent run-scoring trait, because the context model has no player term. So it is the runs-for-dismissals trade-off, not a separate skill. A gap in cross-season versus within-season cohorts of about 2.7 standard deviations remains unexplained.
24. **What would you do with betting or prediction-market prices?** Nothing yet: I found no confirmed free, timestamped cricket price data with terms that allow publishing derived results. I would use prices only as an efficiency benchmark, allowing for margin, timing, liquidity and limits.
25. **What would change your mind about bowling drift?** A noise model that fits as well and gives q near zero, or the model-free lag covariance: its lag-1 minus lag-4/5 difference for bowling is +0.0008 (interval -0.0002 to +0.0019), which does not by itself show decay. The likelihood evidence rests on the fitted noise.

## 3. The five weakest points

1. **The wicket value.** Its first-innings fit is worse than the tree it replaced (rule (b) failed), and every number that includes wickets depends on it.
2. **Everything is exploratory.** All seasons were seen; margins and some rules were fixed after the IPL was seen; the plan hash has no outside timestamp.
3. **The ceiling assumes no within-season form**, and the data cannot test that assumption at the needed power.
4. **The wicket-component forecast** meets its rule but is the runs-for-dismissals trade-off, not dismissal skill; its reliability cannot be estimated with these tools.
5. **Newcomers and leagues.** Forecast correlations for players new to the IPL are about 0.1 with intervals spanning zero; league strength is identified only by players who moved; the forecast intervals under-cover (0.73 and 0.66 for a nominal 80%).

## 4. Exercises to do yourself

1. Simulate players with no skill and a trend in the league mean; compute the pooled and the centred adjacent-season correlations and match them to §1.7.
2. Take a toy resource function, compute V, and verify by simulation that E[x | state] = 0 for a V that depends only on the state.
3. Write a Kalman filter for one player by hand; confirm that q = 0 reproduces shrinkage, then maximise the likelihood over q on simulated data and build the simulated null for the LR test.
4. Reproduce the first primary test of plan I01 (other leagues, batting) from the raw JSON files without the package.
5. Break `bootstrap_two_way` (resample rows) and see which tests fail; do the same for the demeaning step in `repeatability.demean_pairs`.
6. Simulate unequal halves and show that the published odd/even ceiling runs low.
7. Implement TOST and the Holm adjustment and apply them to the four tests of plan I01.
8. Write the permutation test for lag-1 dependence and show why its null mean is not zero when innings differ.
9. In the separate auction archive, check the 2027 manifest, read `FROZEN_2027.md`, and write down what publishing its hash commits you to.
10. Read `README.md.tmpl` and `readme.py`, then change a table value and watch the test fail.
