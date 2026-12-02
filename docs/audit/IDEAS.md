# Phase 2: ideas, scores, power and a recommendation

Nothing here has been run on outcomes. Power numbers use real sample sizes and noise levels from your data, with effect sizes as grids. Where I quote an effect from the audit, I say so. Labels: **[V]** computed or confirmed, **[I]** inference, **[G]** guess.

## Recommendation: four ideas

| Slot | Idea | Question | Power (80% unless stated) | Why |
|---|---|---|---|---|
| Fair test of the headline | **I01** Season-corrected repeatability, outside the IPL | Is the context-adjusted runs rating as repeatable as strike rate and economy (within ±0.15), once era drift is removed? | Non-IPL leagues, 1,192 batting pairs: 0.97 if the true gap is 0 (0.61 at ±0.10). IPL alone: 0.09 at ±0.10 | The audit's main correction, tested where I have not looked. A bounded null is a fine result. |
| Decision | **I08** Toss and venue: do captains maximise? | Does the chase advantage differ by venue by at least 5 points, and do toss decisions follow it? | All leagues, 113 venues: 0.85 at 5 points. IPL alone: 0.40 | The Romer-style question. Cricsheet already has toss, venue and result. |
| Method extension | **I03 + I19** Persistence and calibration | How persistent is T20 skill, with a noise model that is fitted rather than assumed, and are the predictive intervals honest? | Bowling drift q = 0.0002: 0.80; interval calibration off by 10% in spread: 0.80 (n = 714) | Resolves audit C3 and C4 with one estimator. |
| Wildcard | **I34** Within-innings dependence | After state, skill and balls faced, does the last ball's outcome predict the next ball's? | Detectable if the lag-1 autocorrelation is outside ±0.006 | Cheap, falsifiable, probably null, and has a known pitfall (short sequences bias naive tests). |

Market question: **not recommended now.** I found no confirmed free, timestamped cricket price data whose terms allow publishing derived results (details below). If you want it, the next step is to ask the data holder, not to download anything.

Reserves, in order: **I06** dismissal types (power 0.85), **I09** bowler workload (detectable at 0.019 runs per ball per 10 recent overs). I02 (a prospective wicket-component test) is folded into slot 1 as a secondary hypothesis.

## Cricket first: what is chosen, and by whom

Every ball is a joint decision under a trade-off the data already show: a batter picks a point on a runs-versus-dismissal frontier, a bowler picks lines and lengths, and a captain picks who bowls, who bats when, and the toss. The audit found the footprint of this: batters whose runs forecast is higher have a *worse* later wicket component (r = −0.16 [−0.24, −0.07]). Ratings built from a single number conflate three things:

1. **Talent**: where the frontier sits (shifted by skill).
2. **Intent**: where on the frontier the player chooses to stand, which depends on role, state and team.
3. **Opportunity**: who plays, in which position, against whom. This is chosen by captains.

What a team can actually decide, and what the data record: the toss (recorded), the XI (recorded), batting order (recorded), bowling order and overs (recorded), the substitute under the Impact Player rule (a `replacements` field exists), review calls (a `review` field exists). What it decides but the data do not record: field settings, line and length, pitch, dew, the bowler's style and the batter's hand.

## Evidence and its limits

- Literature was checked by two AI agents using web search. "Verified" means a bibliographic listing (publisher, DOI, RePEc, NBER, arXiv, journal) matched title, authors, year and venue. **Full texts were not read.** What each source "supports" comes from abstracts and snippets. † marks items whose details differ or were seen only through secondary sources. Nothing was invented; two items were not found (below).
- **Corrections to my own list:** the DLS paper is a 2016 *Journal of the Operational Research Society* article, not *Statistical Science*; the fielding paper is JORS 2018, not PLOS ONE. No primary description of WASP was found (Wikipedia and a university news item credit Scott Brooker and Seamus Hogan; I do not cite a paper). Parker, Burns and Natarajan (2008) and de Silva and Swartz (1997) were not found. No peer-reviewed study of the Impact Player rule turned up.
- Scores below are my judgement. Simulations use few repetitions (30–60 for the slow ones), so power values carry about ±0.08 error.

## Thirty-eight ideas, scored

Scores 1–5, higher is better: **M** mechanism plausibility, **N** novelty, **D** data in hand, **P** power (from the simulations where run, else judgement), **L** leakage safety, **E** low effort. Total = M+N+D+P+L+E (max 30). Value for **Q**uant research, PhD **E**conomics, **A**I-lab applications.

| ID | Idea | M | N | D | P | L | E | Total | Q | E | A | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| I37 | Stabilisation table (reliability by balls, variance components) | 5 | 2 | 5 | 5 | 5 | 5 | 27 | 3 | 2 | 3 | Scaffold |
| I19 | Interval calibration and uncertainty-aware ranking | 5 | 2 | 5 | 4 | 5 | 4 | 25 | 4 | 3 | 4 | **Top 8** |
| I01 | Season-corrected repeatability, multi-league, equivalence | 5 | 2 | 5 | 4 | 4 | 4 | 24 | 4 | 4 | 3 | **Top 8** |
| I02 | Prospective wicket-component forecast | 4 | 3 | 5 | 3 | 5 | 4 | 24 | 4 | 3 | 3 | **Top 8** |
| I06 | Dismissal-type split (DIPS analogue) | 4 | 3 | 5 | 4 | 4 | 4 | 24 | 3 | 3 | 3 | **Top 8** |
| I08 | Toss and venue chase advantage; captain optimality | 4 | 3 | 5 | 3 | 5 | 4 | 24 | 3 | 5 | 3 | **Top 8** |
| I33 | Marcel-style baseline for T20 | 4 | 1 | 5 | 4 | 5 | 5 | 24 | 3 | 2 | 2 | Scaffold |
| I03 | Persistence estimator: fitted-noise drift, lag-decay IC | 5 | 3 | 5 | 3 | 4 | 3 | 23 | 5 | 3 | 4 | **Top 8** |
| I34 | Within-innings dependence (hot hand, settling in) | 3 | 3 | 5 | 4 | 4 | 4 | 23 | 3 | 5 | 3 | **Top 8** |
| I36 | Run expectancy and win-probability tables | 5 | 2 | 5 | 3 | 5 | 3 | 23 | 3 | 3 | 3 | Scaffold |
| I05 | Intent versus ability (two-factor outcome model) | 5 | 4 | 5 | 2 | 4 | 2 | 22 | 4 | 3 | 4 | **Top 8**, dropped on power |
| I07 | Other-end pressure (tandem bowling) | 3 | 4 | 5 | 2 | 4 | 4 | 22 | 2 | 3 | 2 | Also simulated |
| I09 | Bowler workload and rest | 3 | 3 | 4 | 4 | 4 | 4 | 22 | 2 | 4 | 2 | Also simulated; reserve |
| I12 | Monotone, target-aware wicket value | 5 | 2 | 5 | 2 | 5 | 3 | 22 | 3 | 2 | 3 | Fix, not a test |
| I22 | Partnership and non-striker effects | 3 | 4 | 5 | 2 | 4 | 4 | 22 | 2 | 3 | 2 | Not simulated |
| I13 | League translation offsets from movers | 5 | 3 | 5 | 2 | 3 | 3 | 21 | 4 | 3 | 3 | |
| I16 | Forecast the whole outcome distribution (multinomial) | 4 | 3 | 5 | 3 | 4 | 2 | 21 | 4 | 3 | 5 | |
| I18 | Talent versus opportunity: playing-time model | 4 | 3 | 4 | 3 | 4 | 3 | 21 | 3 | 5 | 3 | |
| I04 | Within-season form versus skill | 4 | 3 | 5 | 1 | 4 | 3 | 20 | 4 | 3 | 2 | Also simulated; dropped |
| I10 | Do ratings add to team Elo in predicting matches? | 4 | 2 | 5 | 2 | 4 | 3 | 20 | 4 | 3 | 3 | |
| I14 | Cold-start newcomers with hierarchical priors | 4 | 3 | 5 | 2 | 3 | 3 | 20 | 4 | 3 | 3 | |
| I11 | Impact Player rule, difference in differences | 3 | 3 | 4 | 3 | 3 | 3 | 19 | 2 | 5 | 2 | |
| I17 | Selection-corrected forecast evaluation | 4 | 3 | 3 | 2 | 4 | 3 | 19 | 3 | 5 | 2 | |
| I20 | Regime change around 2023 | 3 | 2 | 5 | 3 | 3 | 3 | 19 | 3 | 3 | 2 | |
| I23 | Batting-order efficiency | 4 | 3 | 5 | 2 | 3 | 2 | 19 | 3 | 4 | 2 | |
| I24 | Bowling allocation by captains | 4 | 3 | 5 | 2 | 3 | 2 | 19 | 3 | 5 | 2 | |
| I21 | Clutch and leverage persistence | 2 | 3 | 5 | 1 | 4 | 3 | 18 | 3 | 4 | 2 | Dropped |
| I27 | Batter-by-venue fit | 3 | 2 | 5 | 2 | 3 | 3 | 18 | 3 | 2 | 2 | |
| I35 | Replacement level and team-season validity | 4 | 3 | 3 | 2 | 4 | 2 | 18 | 4 | 3 | 2 | |
| I38 | Umpire and review effects | 2 | 3 | 4 | 2 | 4 | 3 | 18 | 1 | 3 | 1 | |
| I25 | Matchup shrinkage by bowler type | 5 | 3 | 1 | 3 | 3 | 2 | 17 | 4 | 3 | 4 | Blocked: no bowling style |
| I28 | Fielding value | 4 | 3 | 2 | 2 | 4 | 2 | 17 | 3 | 3 | 2 | Blocked: no drops or positions |
| I31 | Market-efficiency benchmark against prices | 4 | 4 | 1 | 3 | 3 | 2 | 17 | 5 | 5 | 3 | Blocked: no data |
| I32 | Forecast stacking and combination | 2 | 1 | 5 | 1 | 4 | 4 | 17 | 2 | 1 | 2 | Killed |
| I26 | Handedness splits | 4 | 2 | 1 | 3 | 3 | 3 | 16 | 3 | 2 | 2 | Blocked: no hand |
| I15 | Ageing with selection | 5 | 2 | 1 | 2 | 3 | 2 | 15 | 3 | 4 | 2 | Blocked: no birth dates |
| I29 | Auction winner's curse | 5 | 3 | 1 | 2 | 2 | 2 | 15 | 4 | 5 | 2 | Blocked: no unsold, base prices or purses |
| I30 | Squad optimisation under purse and overseas limits | 4 | 3 | 1 | 1 | 3 | 1 | 13 | 4 | 4 | 3 | Blocked |

"Top 8" means the eight highest totals among testable ideas. Scaffolds (I33, I36, I37) are baselines every plan starts from, not tests. Ties on 22 were broken by the highest single application value, then novelty, which put I05 in eighth place. I also simulated three ideas just below the cut (I04, I07, I09) because their power was in doubt.

## Power for the top eight, plus three

Setup [V]: real exposures from your data; noise terms from the audit; effect sizes are grids. Scripts: [docs/audit/power/](power/) (`exposures.py`, `power_a.py` to `power_d.py`; they read data and write nothing).

| ID | Test statistic | Result | Verdict |
|---|---|---|---|
| I01 | Difference in season-demeaned adjacent-season *r*, adjusted rating minus raw statistic. SE scaled from the audit's bootstrap (0.057 at 585 pairs) | MDE 0.16 on the IPL's 585 pairs. 1,192 batting pairs outside the IPL (1,777 including it): equivalence at ±0.15 has power 0.97, at ±0.10 0.61 | **Keep**, with a ±0.15 margin. The IPL alone cannot settle it. |
| I03 | Likelihood-ratio test of q = 0 on the real eight-league panel, noise multiplier fitted. 30 repetitions | Batting q = 0.0003: 0.77; bowling q = 0.0001: 0.30; 0.0002: 0.80; 0.0005: 1.00. Size 0.03 (bat) and 0.07 (bowl) | **Keep**, with one warning below. |
| I19 | Binomial test of 80% interval coverage | n = 714: spread misstated by 10%: 0.80; by 15%: 0.98 | **Keep.** |
| I02 | Prospective *r* > 0 for the batting wicket component, taking the audit's *r* = 0.19 as true | IPL season alone (n = 80): 0.55. All leagues (about 470 batter-seasons a year): 1.00; if the true *r* is 0.10, about 0.7 | **Keep as secondary.** The 0.19 was found after looking and may be inflated. |
| I06 | Difference in estimated between-bowler spread (CV) of bowled/lbw and caught rates, 137 IPL careers with 600+ balls | True CV 0.3 versus 0.2: 0.85; 0.4 versus 0.2: 1.00 | **Keep (reserve).** |
| I08 | Heterogeneity test across venues (Cochran's Q) | IPL, 22 venues with 10+ matches: 5-point spread 0.40, 8-point 0.79. All leagues, 113 venues: 0.85 and 1.00 | **Keep, all leagues only.** |
| I34 | Lag-1 autocorrelation of ball residuals within a batter's innings; permutation null, 60 draws | SD 0.0021, so MDE 0.006 (IPL) | **Keep.** Plausible magnitudes are unknown. |
| I05 | Gain in forecast *r* from separating intent and ability, using the audit's paired SE (about 0.026) | MDE about 0.07; every variant gain seen so far is 0.01–0.02 | **Drop** as a forecasting test. |
| I04 | Lag-1 minus far-lag covariance of match-level residuals | Even a form spread (0.09 runs a ball) larger than the whole skill spread (0.07) is found only 23% of the time | **Drop.** It also means the noise-ceiling form caveat (audit C4) cannot be settled from this data. |
| I07 | Cluster-robust SE of the other-end bowler's pass-through | MDE 0.20 (IPL) and 0.095 (eight leagues) | **Drop** as a detection test; it could only bound the effect. |
| I09 | Cluster-robust SE of runs a ball on overs bowled in the previous four days, bowler fixed effects | 59,538 bowler-matches; MDE 0.0019 per over (0.019 per 10 overs) | **Reserve.** Identification is the problem, not power. |

**Warning on I03.** The simulation assumes the noise has the right shape up to a multiplier. In the audit, the best-fitting noise falls as a power of sample size, and bowling's p-value moved from far below 0.001 to 0.39 with the noise model. Real power will be lower than shown unless the variance function is fitted too, and with a misspecified multiplier and no refit the test rejects a true q = 0 every time (rejection rate 1.00 in the simulation). The plan must fit the variance function and show the false-positive rate.

## Borrowed ideas: mapping, breaks, data, test

Each bullet: **source** (what it supports / what it does not). Mapping. Breaks in cricket. Data. Falsifiable test.

### Baseball

- **Lindsey 1963, *Operations Research* 11(4), doi 10.1287/opre.11.4.477** (origin of run expectancy and win probability by state / US baseball states only). Ball-by-ball value as the change in expected runs. Cricket's state includes balls left, wickets in hand and a target, and the wicket value must be non-increasing in wickets lost. Have it. **Test (I36, I12):** a monotone run-expectancy table reproduces the observed remaining-runs curve out of sample; the current wicket cost does not (audit M7).
- **Efron & Morris 1975, *JASA* 70(350), doi 10.1080/01621459.1975.10479864; Brown 2008, *AOAS* 2(1), doi 10.1214/07-AOAS138** (empirical Bayes beats raw averages for next-period batting averages / 18 players and one season; in-season horizon). The project's shrinkage. Cricket small samples and skill that correlates with sample size (audit M9). Have it. **Test (I03):** shrinkage towards a size-dependent mean beats shrinkage to the weighted mean on out-of-sample log score.
- **McCracken 2001, Baseball Prospectus** (pitchers control little of what happens on balls in play / web article, later softened by its author). Controllable and uncontrollable outcomes. In cricket, bowled and lbw dismissals are mostly bowler-driven; caught involves batter and fielder. Have the dismissal kinds. **Test (I06):** the spread of true bowled+lbw rates across bowlers exceeds that of caught rates, at CV 0.3 versus 0.2.
- **Carleton, "stabilization" columns, Baseball Prospectus†** (a published sample size at which a statistic is half signal; both pages I found were paywalled and are later commentary). Stabilisation points. Needs match-clustered noise, not ball-level independence (audit C4). Have it. **Test (I37):** reliability by balls with a match-clustered noise term.
- **Tango, Lichtman & Dolphin, *The Book* (2007, ISBN 978-1-59797-129-4); Marcel (Tango's web description)†** (platoon splits, park factors, and a three-year weighted, regressed forecast / not peer reviewed; Marcel's regression constant differs by version). The simplest baseline for any forecast. Weights 5/4/3 for three seasons plus regression to the mean; no age term here. Have it. **Test (I33):** the project's blend must beat a Marcel baseline by more than 0.03 in *r* (the audit's paired SE is 0.026).
- **Jensen, Shirley & Wyner 2009, *AOAS* 3(2), doi 10.1214/08-AOAS228** (hierarchical shrinkage for fielders using ball-in-play locations / needs location data). Hierarchical fielding value. Cricket has no fielding locations or drops. Blocked (I28).
- **Fast 2011, "Spinning Yarn: Removing the Mask," Baseball Prospectus†** (an undetected hidden-value effect, catcher framing / no cricket tracking analogue). Hidden value that raw statistics miss. In cricket the nearest is the non-striker or other-end effect. Have it. **Test (I07, I22):** other-end skill coefficient above 0.095; dropped for power.
- **Acharya et al 2008, *JQAS* 4(2), doi 10.2202/1559-0410.1108** (park factors from the whole schedule). Venue effects. Used in effects already; batter-by-venue fit needs bowler style. **Test (I27):** not run.
- **Fair 2008, *JQAS* 4(1)†; Bradbury 2009†; Lichtman's delta method (web)†** (ageing curves, with disputed survivor bias). Ageing with selection. Needs birth dates, which the data lack. Blocked (I15).
- **Hakes & Sauer 2006, *JEP* 20(3), doi 10.1257/jep.20.3.173** (baseball's market corrected on-base mispricing once it became known / MLB salaries). Price versus skill. Needs unsold players, base prices and purses. Blocked (I29).
- **Clutch hitting (Cramer 1977†, SABR; summaries say it does not persist)**. Leverage-weighted skill. **Test (I21):** persistence of leverage-weighted residuals; dropped, because noise swamps any plausible persistence.

### Basketball

- **Rosenbaum 2004, 82games.com†; Sill 2010, MIT Sloan; Macdonald 2012, *JQAS* 8(3), doi 10.1515/1559-0410.1447 (hockey)** (adjusted plus-minus and its ridge version, with out-of-sample validation, using more frequent outcomes to cut noise / conference and web sources; the on-court shift structure has no cricket analogue). The project's crossed ridge is a RAPM analogue. Priors from box-score models (the EPM page describes this; company documentation, not peer reviewed) would map to role-based priors. Have it. **Test (I13):** a role- and league-informed prior beats a zero prior for newcomers; underpowered (125 and 182 newcomers).
- **Kubatko, Oliver, Pelton & Rosenbaum 2007, *JQAS* 3(3), doi 10.2202/1559-0410.1070** (possession-based rates and four factors). Per-possession efficiency; cricket's unit is the ball, with a wicket cost. Have it. Informs I12.
- **Cervone et al 2016, *JASA* 111(514), doi 10.1080/01621459.2016.1141685; Goldsberry 2012, Sloan; Franks et al 2015, *AOAS* 9(1), doi 10.1214/14-AOAS799** (expected possession value, shot quality, spatial defence / all need tracking data). Not available for cricket: no ball tracking, pitch maps or field positions. Blocked. The state-value idea survives as I36.
- **Usage versus efficiency, lineup and stint effects**: usage maps to intent (I05); lineups to partnerships (I22). No peer-reviewed source seen for either; I do not cite one.
- **DARKO:** its method page was not found. I cite nothing from it.

### Football

- **Rathke 2017, *JHSE* 12(2); Brechot & Flepp 2020, *J Sports Economics* 21(4), doi 10.1177/1527002519897962** (expected goals as a luck-adjusted guide to future performance / goals are rare; T20 has many scoring events). Finishing skill versus luck is the wicket question (I02, I06).
- **Decroos et al 2019, KDD, doi 10.1145/3292500.3330758; Singh c.2018 (xT, web); Fernández, Bornn & Cervone 2021, *Machine Learning*, doi 10.1007/s10994-021-05989-6** (value every action by the change in scoring probability / needs event or tracking data for every action). Cricket's ball outcome is already the action. The transferable piece is crediting by change in state value, as in I36.
- **Müller, Simons & Weinmann 2017, *EJOR* 263(2), doi 10.1016/j.ejor.2017.05.005** (market values from statistics). Price from statistics needs prices.

### Other sports

- **Yurko, Ventura & Horowitz 2019, *JQAS* 15(3), doi 10.1515/jqas-2018-0010** (expected points, credit split by multilevel models, uncertainty by resampling). Closest template to this project's design.
- **Carter & Machol 1978, *Management Science* 24(16); Romer 2006, *JPE* 114(2):340–365; Kovash & Levitt 2009, NBER w15347** (coaches depart from optimal fourth-down choices; deviations from minimax / NFL and MLB; the paper shows departures, not their cause). Toss decisions as the cricket fourth down. A captain's choice is not randomised, and unobserved conditions (dew, pitch) may justify it. Have toss and result. **Test (I08):** venue spread at least 5 points, and choices follow it.
- **Schuckers & Curro 2013, THoR, Sloan; goalie evaluation (SMU Data Science Review 2018†)** (hockey ratings with context; save percentage is noisy). Score effects have a cricket analogue in chasing versus defending. Weak support only.
- **Klaassen & Magnus 2001, *JASA* 96(454); Morris 1977†** (points in tennis are almost, but not exactly, independent; point importance). Ball importance in T20 needs a win-probability model (I36). **Test (I34, I21):** leverage does not change persistence; dependence between balls is below 0.006.
- **Broadie 2012, *Interfaces* 42(2):146–165** (strokes gained as change in expected strokes). Same state-differencing idea as I36.
- **Elo 1978†, Glickman 1999†, Herbrich et al 2006 (TrueSkill)†; Kovalchik 2016, *JQAS* 12(3), doi 10.1515/jqas-2015-0059** (rating systems with uncertainty; one tennis comparison found a bookmaker consensus best overall, per a citing summary I did not check). Rating connectedness across pools is the league-translation problem (I13).
- **Benter 1994†; Sauer 1998, *JEL* 36(4); Snowberg & Wolfers 2010, *JPE* 118(4); Levitt 2004, *Economic Journal* 114(495); Wolfers & Zitzewitz 2004, *JEP* 18(2); Forrest, Goddard & Simmons 2005, *IJF* 21(3)** (prices as benchmarks, with biases / not cricket). Prices as an efficiency benchmark; see the market section.

### Existing cricket work

- **Duckworth & Lewis 1998, *JORS* 49(3):220–227, doi 10.1057/palgrave.jors.2600524; the DLS extension, *JORS* 67(12):1469–1480, 2016†** (resources: overs and wickets left). A resource table is the right object for wicket value (I12). Fitted to limited-overs matches; not a player model.
- **Clarke 1988†; Preston & Thomas 2000†; Swartz et al 2006, *Computers & Operations Research* 33(7):1939–1950** (dynamic programming for scoring rates; batting orders by simulated annealing / one-day cricket, no bowling effects). Decision value for batting order and intent (I23). Listings only, abstracts not seen for the first two.
- **Kimber & Hansford 1993, *JRSS A* 156(3), doi 10.2307/2983068** (batting average rests on an unrealistic assumption; survival methods). Wicket hazard modelling (I12, I34).
- **Allsopp & Clarke 2004, *JRSS A* 167(4), doi 10.1111/j.1467-985x.2004.00505.x** (team strengths, home advantage). Team-level only.
- **Davis, Perera & Swartz 2015, *Journal of Sports Analytics*, doi 10.3233/JSA-150002; Perera, Davis & Swartz 2018, *JORS* 69(8)†** (simulator-based T20 player value; fielding from commentary text). Closest published relatives. No out-of-sample forecast test seen in the abstract.
- **Rastogi & Deodhar 2009, IIMA working paper†** (attribute regression on IPL bid prices; explains prices, not later performance).
- **Dawson et al 2009, *JORS* 60(12)†** (toss and batting first in day-night internationals). Supports I08's setting; not franchise T20 and not dew.
- **Bowler workload: McNamara et al 2017, *Sports Medicine*†** (injury-focused). Supports the question, not a performance effect (I09).
- **Impact Player rule:** no peer-reviewed work found. I11 would be a first look, not a replication.

### Quant ideas

| Idea (source) | Mapping | What breaks | Data | Test |
|---|---|---|---|---|
| State space with fitted noise | A random-walk skill plus noise is the working model | Noise depends on sample size and match effects (audit F7) | Have | I03: fitted variance function, then LR for q |
| Empirical-Bayes ranking (Laird & Louis 1989, *J Educational Statistics* 14(1)) | Posterior rank intervals instead of point ranks | Gaussian model, heavy-tailed noise | Have | I19: how many top-10 players are distinguishable |
| Proper scoring and calibration (Gneiting & Raftery 2007, *JASA* 102(477)) | Score predictive distributions, not only *r* | Needs a predictive variance | Have | I19: coverage within 75–85% for the 80% interval |
| Information coefficient and its decay (Grinold 1989, *J Portfolio Management*†) | Forecast *r* by horizon, a model-free check on drift | The law assumes independent bets; players are not independent | Have | I03: lag-1 to lag-5 *r* against what q implies |
| Forecast combination (Bates & Granger 1969†) | Weight models by error covariance | The project's own comparison found no gain | Have | Killed (I32) |
| Winner's curse (Thaler 1988, *JEP* 2(1); Kagel & Levin 1986, *AER*) and the NFL draft (Massey & Thaler 2013, *Management Science* 59(7)) | Auction buyers overpay for the most-hyped | Needs unsold players, base prices and purses | **Missing** | Blocked (I29) |
| Hot hand (Miller & Sanjurjo 2018, *Econometrica* 86(6), doi 10.3982/ECTA14943) | Dependence between consecutive balls | Short sequences bias naive tests; they are an exact analogue for ~15-ball innings | Have | I34: permutation test within innings |
| Regime change | Run environment shifted in 2023 | Many concurrent changes | Have | I20, not pursued |
| Covariance across players; squad optimisation | Team output variance from correlated players | Needs prices, purses and overseas limits | **Missing** | Blocked (I30) |

### Markets: what I found

- **Betfair historical data** [I]: a free "Basic" tier exists (one-minute last-traded price, no volume, data since 2016). I could not confirm cricket coverage or whether results derived from it may be published; developer terms I saw cover personal betting use and require approval for commercial contexts.
- **Polymarket:** a price-history interface exists; its terms prohibit scraping and list the United Kingdom as a restricted jurisdiction. **Kalshi:** historical endpoints are documented; I saw no terms. I did not check cricket coverage on either.
- **Football-data.co.uk:** football only, private use. **OddsPortal:** terms prohibit scraping and commercial use.
- No free timestamped cricket odds dataset or academic odds dataset was found. I did not find a source addressing the legality of analysis alone; the binding limits I can cite are contractual.
- **Rules for any market work:** prices as an efficiency benchmark only; allow for the bookmaker margin, timing, liquidity and stake limits; no bets; no call of a correlation "alpha". I have downloaded nothing and will not without your say-so.

## Kill list

| Idea | Reason |
|---|---|
| I04 form vs skill | Not detectable (23% even at a spread above the skill spread) |
| I05 as a forecasting test | MDE 0.07 against plausible gains of 0.01–0.03 |
| I07 other-end pressure as a detection test | MDE 0.095 even pooled; could only bound |
| I12 as a test | Fix it (audit M7); the effect on forecasts is at most 0.023 |
| I21 clutch | Leverage-weighted samples are too noisy to show small persistence |
| I32 stacking | Your comparisons found nothing; the audit confirms complexity adds no detectable gain |
| I15, I25, I26, I28, I29, I30, I31 | Need data you do not have (see below) |
| Price as a signal | Already tested (H2 failed on 2023–26); the frozen 2027 test remains |
| I10, I11, I14, I17, I20, I22–I24, I27, I35, I38 | Lower total than the cut and no cheap powered test; revisit only if a recommendation fails |

## What needs data you do not have

- **Ball tracking** (pitch maps, speed, swing, line and length): matchups, shot quality, expected-wickets models, fielding.
- **Bowling style and batting hand:** matchup shrinkage, platoon splits, venue-by-style fit.
- **Birth dates:** ageing curves with selection.
- **Time of day, weather, dew:** only seasons and venues are in Cricsheet; no clock times.
- **Fielding positions, drops, field settings.**
- **Auction extras:** unsold players, base prices, purses, retentions.
- **Prices or odds with timestamps and a licence that allows publishing results.**

The Cricsheet identity file links players to external profile pages, which could supply some of this; I have not checked those sites' terms, and I will ask before any download.

## Prospective test and public timestamp

Old seasons cannot be a fresh holdout; everything below is exploratory on them. For prospective tests:

1. **Write the plan first** in `docs/audit/PLAN_<idea>.md` (hypothesis, sample, metric, baselines, success rule, variants, multiplicity), with the code frozen and its SHA-256 recorded, as the 2027 manifest does.
2. **Publish only the hash** (and later the files) somewhere timestamped by a third party before the data arrive. Candidates: a public commit or release in a repository you choose, or a registry such as OSF; I have not checked their terms. **You decide whether anything goes public.**
3. **Data windows:** the 2027 IPL season, the other leagues' next seasons as Cricsheet publishes them, and the IPL 2027 auction for the existing frozen test, which stays separate.
4. **Power:** one IPL season is about 80 batters. One season across all leagues is about 470. Plans that need more than one IPL season use the other leagues as the prospective sample.
5. **Rules:** run once; report every variant tried, including failures; any change after the hash is a deviation, reported with the first run kept.

## Decisions for you

- Which of the four to plan in Phase 3, and whether to keep I06 or I09 as the reserve.
- Whether to ask a data holder about price data (market slot), or leave the slot empty.
- The hash question from the audit is still open and has a deadline (16 December, reported).
