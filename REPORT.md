# ChatGPT and the Occupational Labor Market: Evidence from a Reweighted Difference-in-Differences Design

## Summary

ChatGPT's public release on November 30, 2022 prompted forecasts of large job losses in writing-, analysis- and communication-intensive work. This study asks whether occupations highly exposed to language-model AI saw different employment or wage growth afterward than comparable, less-exposed occupations. It uses a balanced panel of 748 detailed U.S. occupations observed each May from 2019 to 2025.

A simple difference-in-differences comparison suggests exposed occupations *gained* 6.9% in employment. That estimate does not hold up: the two groups were diverging well before ChatGPT, and the same design finds an equally large effect for a fictitious 2021 release. After reweighting comparison occupations to match exposed ones on pre-2022 pay and growth, the pre-trends disappear, including in 2021→22, a year the weights never saw. With this design:

- employment shows **no detectable effect** (+1.9%, 95% CI −1.0% to +4.9%);
- **relative wages fell about 1.9%** (−2.9% to −1.0%), with the gap opening in 2024–25. The interval stays below zero with occupation-group clustering, with a bootstrap that re-estimates the weights, and with occupations weighted by employment. It also holds with 2019–20 wages put on the estimation method BLS adopted in May 2021 (−2.4% on the occupations where that can be measured).

Two findings temper the wage result. An exposure-group linear trend, fitted on the pre-release years only, passes its own pre-trend test and finds no wage effect (−0.1%). And a placebo that matches only on data before a fake 2021 release finds a wage gap of similar size (−1.8%, not significant), opening during the 2020–22 wage compression. Coincident shocks to white-collar work cannot be ruled out either. These results agree with recent studies that find little change in employment or earnings at the occupation level so far (see *Related evidence*).

## 1. Data

**Outcomes.** BLS Occupational Employment and Wage Statistics (OEWS), national cross-industry estimates for May 2019 through May 2025. Each estimate gives employment, mean annual wage, and median annual wage for each detailed (6-digit SOC) occupation. BLS suppression codes (`*`, `**`) and top-coding markers (`#`) are treated as missing. Mean wages are never top-coded in this panel.

**SOC harmonization.** BLS phased in the 2018 SOC across these years. In May 2019 and 2020 it published 30 "hybrid" codes that combine occupations reported separately from 2021. Example: 15-1256 covers software developers and software quality-assurance testers. Separate codes are aggregated back to the hybrid definitions for 2021–2025:
- employment is summed;
- wages are employment-weighted (exact for means, an approximation for medians);
- a unit-year is missing if any component is missing.

Without this step, several large, highly exposed occupations would appear to vanish in 2021. Keeping occupations with employment reported in all seven years gives a balanced panel of 786 units and 5,502 occupation-years.

**Method break.** From May 2021 BLS produces OEWS estimates with a new model-based method (MB3), so the official May 2019 and 2020 estimates come from the old method. Year effects absorb a method change common to all occupations, but not one that differs between exposed and comparison occupations. BLS's research estimates for 2019–20 on the new method are published only by state × NAICS sector, with no national rows, and about 19% of cells have suppressed employment. Adding up the cells recovers only 87% of national employment for the median occupation, so they cannot replace the panel's employment. They can measure the break in mean wages:
- for each occupation, the MB3 national mean wage is the employment-weighted mean over the 50 states + DC × 20 sectors cells that report both employment and a mean wage;
- this is reliable only where those cells cover most of the occupation's employment. The spread of log(MB3 / official) is about 0.03 above 85% coverage but 0.13 below 50%, so the check uses the 547 scored occupations with at least 70% coverage in both years;
- on those occupations the switch moves 2019 mean wages by −0.7% at the median (−0.2% in 2020). It is no different for exposed occupations: the exposed-minus-comparison difference is −0.1% in 2019 and +0.4% in 2020, both within 1.7 standard errors of zero.

Section 5 re-runs the main designs with 2019–20 wages on the MB3 basis.

**Exposure.** The treatment variable is the Language-Modeling AI Occupational Exposure index of Felten, Raj & Seamans (2023). It scores how strongly an occupation's O\*NET abilities overlap with what language models can do. Their original 2021 AIOE, which covers ten AI applications, serves as a robustness check (correlation 0.98 across occupations). Both indices use SOC 2010 codes. They are mapped to SOC 2018 with the O\*NET 2010→2019 crosswalk, averaging when several 2010 codes map into one 2018 code; hybrid units take the 2021-employment-weighted average of their components. Twelve OEWS codes that combine several SOC occupations (e.g. 13-1020, buyers and purchasing agents; 29-2010, clinical laboratory technologists and technicians) take the average of their parts. 748 occupations receive a score; the 38 that don't are all residual "All Other" or "Miscellaneous" categories.

**Treatment.** In the main specification, an occupation is *exposed* if its LM-AIOE score is above the median (374 vs. 374 occupations). The post period starts with the May 2023 survey.

## 2. Why a naive comparison fails

Exposed occupations differ sharply from the rest before ChatGPT:
- they paid $77,900 on average in 2019, versus $47,500;
- 78% were in office or professional job families, versus 10%.

Occupation fixed effects absorb level differences like these. The real problem is that the two groups were on **different trajectories**:
- from 2019 to 2021, exposed occupations lost 5.2 log points of employment, versus 12.1 for the comparison group;
- the comparison group's pay grew faster (6.5 vs. 4.7 log points).

The first pattern reflects COVID-era job losses that hit in-person, low-exposure work hardest. The second reflects the compression of the wage distribution during the 2021–23 tight labor market.

An event study of the simple two-way fixed-effects (TWFE) DiD makes this explicit. The exposed–comparison employment gap rises almost linearly: −8.5% (2019), −4.8% (2020), −1.8% (2021), 0 (2022). The joint test that the three pre-period coefficients are zero is rejected (p < 0.001) for both outcomes. The post-2022 coefficients simply continue the line.

A placebo confirms the problem. Restricting to 2019–2022 and pretending ChatGPT arrived in 2021, the simple design finds +6.1% for employment and −1.8% for wages, both highly significant, in a period when nothing happened.

## 3. Design: IPW-reweighted difference-in-differences

The design keeps the DiD structure but changes the comparison group (Abadie 2005; Sant'Anna & Zhao 2020 discuss doubly robust variants).

1. **Propensity model.** A logit of exposure on pre-ChatGPT characteristics only:
   - 2019 log pay and its square;
   - 2019 log employment;
   - 2019→21 employment growth;
   - 2019→21 pay growth.
2. **Weights.** Exposed occupations receive weight 1. Comparison occupations receive $\hat p/(1-\hat p)$, the weight that targets the average effect on the treated (ATT).
3. **Trimming.** Occupations with $\hat p \notin [0.05, 0.95]$ are dropped, leaving 709 (342 exposed, 367 comparison) of the 744 with complete covariates.
4. **Estimation.** The weighted regression is
   $\log Y_{ot} = \alpha_o + \lambda_t + \beta\,(\text{Exposed}_o \times \text{Post}_t) + \varepsilon_{ot}$,
   with standard errors clustered by occupation. The event-study version replaces $\text{Post}_t$ with year indicators (2022 omitted).

**Held-out validation.** Because the weights match 2019→21 growth, the 2019 and 2020 event-study coefficients are close to zero partly by construction, and the joint pre-trend test is weaker evidence than it looks. Growth from 2021 to 2022 is deliberately excluded from the propensity model, so the 2021 coefficient on its own is the honest test: employment p = 0.14, mean wages p = 0.99.

**Placebo design.** For the fake 2021 release, matching on 2019→21 growth would reach into the placebo's "after" period and force the placebo toward zero. The placebo therefore matches on 2019→20 growth only.

| Pre-period characteristic | Exposed | Comparison, raw | Comparison, weighted | Std. diff. raw → weighted |
|---|---|---|---|---|
| 2019 pay (log) | 11.10 | 10.69 | 10.94 | 1.17 → 0.43 |
| 2019 employment (log) | 10.98 | 10.72 | 11.12 | 0.16 → −0.08 |
| Employment growth 2019→21 | −0.057 | −0.121 | −0.064 | 0.34 → 0.04 |
| Pay growth 2019→21 | 0.046 | 0.064 | 0.047 | −0.39 → −0.03 |
| *Employment growth 2021→22 (held out)* | 0.044 | 0.029 | 0.031 | 0.13 → 0.11 |
| *Pay growth 2021→22 (held out)* | 0.050 | 0.056 | 0.050 | −0.08 → 0.00 |

Reweighting balances both growth measures and, out of sample, 2021→22 pay growth. It leaves a moderate 2019 pay-level gap and a small gap in held-out employment growth, both discussed under limitations.

**Implementation.** The regression absorbs occupation effects by within-occupation demeaning. This is valid because the weights are constant within occupation. Standard errors use the CR1 cluster-robust formula with the same finite-sample correction as `statsmodels`, whose dummy-variable estimates the code reproduces to machine precision (`tests/test_estimators.py`). These analytic standard errors treat the IPW weights as known. A cluster bootstrap (resampling occupations and re-estimating the propensity model each time) and clustering by SOC minor group (about 100 groups of related occupations) are reported as robustness checks. The fast implementation, about 7 ms per regression, is what makes the permutation tests and the interactive app practical.

## 4. Results

![Event study, two panels. Employment: the simple DiD gap climbs steadily from -8% in 2019 to +4% in 2025, already rising before ChatGPT (pre-trend p = 0.000), while the reweighted gap stays within about 2 points of zero throughout. Mean annual wage: the reweighted gap is flat near zero before 2022 (pre-trend p = 0.85; held-out 2021 p = 0.99), then falls to about -2.4% by 2024-25](reports/figures/event_study.png)

With reweighting, the pre-period coefficients are small and jointly insignificant (employment p = 0.15, mean wages p = 0.85), and so is the held-out 2021 coefficient (p = 0.14 and 0.99).

**Employment.** The pooled estimate is +1.9% (95% CI −1.0% to +4.9%, p = 0.19), and the year-by-year estimates are flat after 2022 (+0.7%, +1.0%, +1.0%). Employment declines larger than about 1% relative to comparable occupations are ruled out. Weighting occupations by their 2019 employment, so that large occupations count more, moves the estimate to −2.3% (−5.7% to +1.2%), still not significant.

**Wages.**
- Mean annual wages in exposed occupations fell 1.9% relative to comparable occupations (95% CI −2.9% to −1.0%); median wages fell 1.7% (−2.7% to −0.6%).
- The gap is negligible in May 2023 (−0.6%, n.s.) and about −2.4% in both 2024 and 2025.
- This timing is what the data structure predicts for a real effect. Each May OEWS estimate pools six semiannual survey panels collected over three years, so May 2023 mostly reflects pre-ChatGPT responses and May 2024–25 increasingly reflect post-release ones.

![Raw trends, indexed to May 2022 = 100. Employment: exposed and reweighted comparison occupations move together before 2022 and end within one point of each other; the unweighted comparison group falls sharply before 2021. Mean wage: the groups track each other until 2022, then exposed wages grow more slowly (about 110 vs. 113 by 2025)](reports/figures/raw_trends.png)

## 5. Robustness

Each row changes one element of the preferred specification (\* = 95% CI excludes zero). For the simple, IPW and job-family designs the pre-trend p is a joint test that the 2019–21 gaps are zero. For the linear-trend design it tests whether the pre-release gaps lie on a straight line. MB3 rows put 2019–20 mean wages, both the outcome and the matching covariates, on BLS's post-2021 method for the occupations where that can be measured reliably; median wages stay official.

| Specification | Employment | Emp. pre-trend p | Mean wage | Wage pre-trend p | Median wage |
|---|---|---|---|---|---|
| Simple TWFE DiD | +6.9* [+4.1, +9.7] | <0.01 | −3.1* [−3.9, −2.4] | <0.01 | −3.2* [−4.0, −2.3] |
| **IPW-reweighted DiD (preferred)** | +1.9 [−1.0, +4.9] | 0.15 | −1.9* [−2.9, −1.0] | 0.85 | −1.7* [−2.7, −0.6] |
| Placebo 2021, simple DiD | +6.1* [+3.3, +9.1] | <0.01 | −1.8* [−2.8, −0.9] | <0.01 | −2.7* [−3.6, −1.7] |
| Placebo 2021, IPW DiD (matched on 2019→20 growth) | +0.4 [−2.6, +3.6] | 0.18 | −1.8 [−4.1, +0.6] | 0.41 | −2.0* [−3.7, −0.3] |
| IPW, post period starts 2024 | +1.7 [−1.2, +4.7] | 0.15 | −2.4* [−3.2, −1.5] | 0.85 | −1.8* [−2.8, −0.8] |
| IPW, general AIOE (2021) | +1.0 [−1.7, +3.8] | 0.13 | −2.2* [−3.5, −1.0] | 0.40 | −1.7* [−2.8, −0.5] |
| IPW, drop computer & math | +2.0 [−0.8, +4.9] | 0.25 | −1.9* [−2.9, −1.0] | 0.83 | −1.7* [−2.7, −0.6] |
| IPW, weights capped at 99th pct | +2.2 [−0.6, +5.1] | 0.14 | −2.0* [−2.9, −1.0] | 0.85 | −1.7* [−2.7, −0.7] |
| IPW, trim [0.10, 0.90] | +1.3 [−1.8, +4.4] | 0.21 | −1.7* [−2.7, −0.7] | 0.78 | −1.5* [−2.5, −0.4] |
| IPW, match on pay level only | +3.9* [+0.6, +7.3] | 0.07 | −2.3* [−4.5, −0.0] | 0.07 | −0.9 [−2.9, +1.0] |
| IPW, SEs clustered by SOC minor group | +1.9 [−1.8, +5.9] | 0.23 | −1.9* [−3.3, −0.6] | 0.89 | −1.7* [−3.0, −0.3] |
| IPW, cluster bootstrap (400 draws) | +1.9 [−1.2, +4.6] | | −1.9* [−5.0, −1.1] | | |
| IPW, 547 occupations with reliable MB3 wages, official data | −0.3 [−3.4, +2.9] | 0.04 | −2.2* [−3.6, −0.7] | 0.81 | −2.3* [−3.9, −0.6] |
| IPW, same occupations, 2019–20 wages on the MB3 method | +0.1 [−3.0, +3.2] | 0.11 | −2.4* [−3.8, −0.9] | 0.48 | −2.5* [−4.1, −0.9] |
| Job-family × year, MB3 occupations, official data | +0.5 [−2.9, +4.0] | 0.72 | −2.9* [−4.8, −1.0] | 0.67 | −1.8* [−3.2, −0.4] |
| Job-family × year, same occupations, MB3 wages | +0.5 [−2.9, +4.0] | 0.72 | −3.4* [−5.3, −1.5] | 0.04 | −1.8* [−3.2, −0.4] |
| IPW, occupations weighted by 2019 employment | −2.3 [−5.7, +1.2] | 0.34 | −1.8* [−3.1, −0.5] | 0.12 | −1.7 [−3.6, +0.3] |
| Simple TWFE, weighted by 2019 employment | +0.5 [−3.1, +4.3] | 0.07 | −4.0* [−5.3, −2.8] | <0.01 | −4.6* [−6.4, −2.8] |
| Job-family × year effects | +1.7 [−1.9, +5.5] | 0.16 | −2.6* [−4.3, −1.0] | 0.47 | −1.8* [−3.4, −0.1] |
| Job-family × year, continuous score (per SD) | +0.8 [−1.8, +3.4] | 0.28 | −1.7* [−2.8, −0.5] | 0.28 | −0.9* [−1.8, −0.1] |
| Exposure-group linear trend (fitted on 2019–22) | −3.7* [−6.6, −0.7] | 0.31 | −0.1 [−1.4, +1.2] | 0.24 | +1.3 [−0.0, +2.7] |
| Exposure-group linear trend, post starts 2024 | −2.4* [−4.6, −0.1] | 0.13 | −0.5 [−1.5, +0.6] | 0.41 | +0.6 [−0.3, +1.6] |

**Placebo.** The simple design finds large, significant "effects" of a fake 2021 release. The reweighted design finds none for employment (+0.4%). For wages it finds −1.8% (not significant; median wages −2.0%, significant). The placebo gap opens in 2021 and 2022, during the 2020–22 compression of the wage distribution, when low-wage pay rose fastest. With weights that see only 2019→20 growth, the comparison group does not track that compression. The preferred design matches 2019→21 growth, which spans the compression, and the 2021→22 change it never saw is flat (p = 0.99). That supports the design, but the placebo shows that relative wage gaps of this size arose before ChatGPT too. The wage estimate is credible only to the extent that matching on 2019→21 growth captures the compression.

**Tech-sector shocks.** The 2022–23 tech layoffs and the 2022 change requiring software R&D costs to be amortized (IRC §174) are the most obvious confounders. Dropping all computer and mathematical occupations, with the propensity model re-estimated, leaves both results intact.

**Matching variables.** Weighting on pay level alone fails the pre-trend test (p = 0.07 for both outcomes) and produces a spurious employment gain. Matching on pre-period *growth* is what makes the design credible.

**Method break.** On the 547 occupations where 2019–20 wages can be put on BLS's post-2021 method, the reweighted wage effect is −2.4% (−3.8% to −0.9%) on the MB3 basis vs. −2.2% (−3.6% to −0.7%) with official data. Both pass the pre-trend test (p = 0.48 on MB3), and the held-out 2021 check also passes (p = 0.45). The job-family design gives −3.4% on the MB3 basis, but there it fails the pre-trend test (p = 0.04), so the comparable row is the official −2.9%. The linear-trend design also fails its linearity test on the MB3 basis. Using all occupations instead, including those whose MB3 aggregate is noisy, shrinks the reweighted estimate to −1.1% with an interval twice as wide. That is what measurement error in the 2019–20 wages and propensity covariates would do, and it disappears once the sample is limited to well-measured occupations. Employment and median wages can't be checked this way.

**Inference.** The wage interval stays below zero when standard errors are clustered by SOC minor group, which allows related occupations to share shocks, and in a cluster bootstrap that re-estimates the propensity model in every draw. Both intervals are wider than the analytic one, which treats the weights as known: the bootstrap standard error for wages is about twice the analytic one (0.0098 vs. 0.0050 log points), and its interval runs from −5.0% to −1.1%. For employment the two agree.

**Workers vs. occupations.** The main estimates weight each occupation equally, so they describe the typical occupation. Weighting by 2019 employment describes the typical worker instead. The wage effect is unchanged (−1.8%). The employment estimate turns negative (−2.3%) but stays insignificant, because a handful of very large occupations now dominate.

**A different identification strategy.** Comparing exposed and less-exposed occupations only *within* the same SOC major group (major group × year effects, no weights) also passes the pre-trend test. It finds no employment effect and a 2.6% wage decline.

**The dissenting specification.** The linear-trend design gives the exposed group its own straight-line trend, fitted on 2019–22 only, and measures how far 2023–25 depart from that line. Its pre-release gaps do lie close to a straight line (linearity test p = 0.31 for employment, 0.24 for wages), so the data cannot reject it. It finds an employment *decline* of 3.7% (−6.6% to −0.7%), or 2.4% from 2024, and no wage effect (−0.1%). The two designs embody different counterfactuals:
- reweighting assumes that comparison occupations with the same 2019–21 trajectory would have kept moving with exposed ones;
- the trend design assumes the 2019–22 gap would have kept widening at the same pace.

The 2019–22 divergence was driven by the COVID shock and recovery and by an unusual period of wage compression, which argues against extrapolating it. But this is a judgment the data cannot settle, and both the employment and the wage conclusions depend on it.

**Specification curve.** The curve covers 48 specifications per outcome:
- exposure index (2) × treatment split (median, tercile, quarter) × estimator (4) × post-period start (2);
- 27 wage specifications pass their pre-trend test (p > 0.10). 26 of the 27 estimates are negative (−6.2% to +0.2%), and 12 are significantly negative. All 18 that pass in the reweighted and job-family designs are negative and none of the 9 linear-trend specifications is significant;
- 29 employment specifications pass. None is significantly positive; 4 are significantly negative (3 linear-trend, 1 noisy quarter split within job families).

![Specification curves of 48 estimates each, sorted from smallest to largest, with marker shape and colour showing the estimator and hollow markers failing (or lacking) a pre-trend test. Employment estimates straddle zero, and the large positive ones all come from the simple DiD, which fails the pre-trend test. Wage estimates from the reweighted and job-family designs that pass are all negative; the linear-trend estimates sit near zero](reports/figures/specification_curve.png)

**Randomization inference.** Treatment status is reshuffled across occupations 500 times, and the full design, including the propensity model, is re-estimated each time. The p-value counts the actual assignment as one of the draws, so it can never be zero:
- employment: p = 0.06. The actual +1.9% is larger than most reshuffled estimates, but it is a gain, not a loss, and the analytic and bootstrap intervals include zero;
- wages: p = 0.002, the smallest possible with 500 draws; no reshuffle produced a wage gap as large as the actual one.

**Dose-response.** Within job families, wage effects grow with exposure: about −1%, −2%, −4% and −4% for the second through fifth quintiles relative to the least-exposed fifth. Employment shows no consistent pattern across quintiles. Individual quintile intervals are wide.

![Dose-response by exposure quintile relative to the least-exposed fifth. Employment effects are near zero in every quintile, with wide intervals. Wage effects grow more negative with exposure: about -0.8% in Q2, -2.2% in Q3 and -3.8% in Q4 and Q5](reports/figures/dose_response.png)

## Related evidence

The results line up with other recent studies that use different data:
- **Humlum & Vestergaard (2025), NBER Working Paper 33777.** Linking Danish surveys of chatbot adoption to administrative records, they find no effect on earnings or hours in exposed occupations, ruling out effects larger than about 2%. This matches the absence of an employment effect here.
- **Brynjolfsson, Chandar & Chen (2025), "Canaries in the Coal Mine," Stanford Digital Economy Lab.** In ADP payroll data, employment of 22- to 25-year-olds in the most exposed occupations fell about 13% relative to less-exposed occupations after late 2022, mainly through reduced hiring, while older workers were unaffected. Occupation totals like OEWS cannot see this kind of change in who is employed, which is one reason a null at the occupation level does not mean nothing changed.
- **Gimbel et al. (2025), Yale Budget Lab.** The U.S. occupational mix has changed only slightly faster since ChatGPT than in earlier waves of new technology, and the faster change began before its release. That fits the pre-existing divergence that sinks the simple DiD here.
- **Hui, Reshef & Zhou (2024), *Organization Science*.** On a large online freelancing platform, freelancers in the most affected occupations, such as writing, lost about 2% of jobs and 5% of monthly earnings after ChatGPT's release. That is a much more exposed and flexible market than the occupation averages studied here.

## Limitations

1. **Coincident shocks.** Monetary tightening in 2022–23, the post-2021 cooling of white-collar hiring, and return-to-office policies all hit well-paid office occupations around the time ChatGPT was released. Reweighting on pre-period pay and growth makes the comparison group resemble exposed occupations on these margins, but it cannot rule out a shock targeted at exposed occupations specifically. If such shocks depressed exposed occupations' pay, the wage estimate overstates ChatGPT's contribution.
2. **Residual imbalance.** After weighting, exposed occupations still paid more in 2019 (standardized difference 0.43), and held-out 2021→22 employment growth differs slightly (0.11). Reweighting only adjusts for observed characteristics.
3. **Counterfactual dependence.** The linear-trend design passes its own pre-trend test and reaches different conclusions: an employment decline and no wage effect. The honest placebo also finds a relative wage gap of similar size in 2020–22. The evidence leans toward the reweighted design, but which counterfactual is right is a judgment the data cannot settle.
4. **Measurement.**
   - OEWS pools three years of survey panels, which delays and dilutes any effect; even May 2025 only partly reflects the post-ChatGPT period.
   - BLS changed its estimation method (MB3) starting with May 2021, so 2019–20 come from a different method than 2021–25. For mean wages the switch is small and unrelated to exposure, and the wage result holds on the new method (see *Data* and *Robustness*). Employment and median wages could not be checked, because the research estimates exist only by state and industry with many suppressed cells.
   - Occupation totals miss reallocation within occupations, such as fewer entry-level hires offset by retained incumbents.
   - The exposure index measures *potential* overlap with AI capabilities, not adoption. It classifies some large occupations (registered nurses, retail salespersons) as highly exposed, which likely biases estimates toward zero.
5. **Horizon.** Two and a half years of post-period data, some of it pooled with pre-period responses, is early for a general-purpose technology.

**Claims, by type.**
- *Descriptive:* exposed occupations' total employment rose 5.7% between May 2022 and May 2025, and their wages grew about 2 percentage points less than comparable occupations' in 2024–25.
- *Causal (conditional on the reweighted design):* no employment effect through May 2025; a modest negative relative wage effect. Under the linear-trend design: a small employment decline and no wage effect.
- *Predictive:* none. The data say nothing about effects as adoption deepens.

**What would strengthen the causal claim:**
- firm- or worker-level data on actual generative-AI adoption with staggered timing;
- hires and separations by occupation and age, to detect entry-level effects;
- additional years of non-pooled occupational estimates.

## Policy implications

The evidence through mid-2025 does not support emergency labor-market interventions aimed at AI-exposed occupations: there is no sign of job losses at the occupation level. The emerging relative wage gap warrants monitoring. The higher-value investment is better measurement:
- single-year occupational estimates;
- hiring and earnings data by occupation and age;
- questions about AI use in establishment surveys.

Methodologically, the contrast between the simple and reweighted estimates is the main lesson for consumers of AI labor-market studies. A statistically significant estimate from a large dataset can be entirely an artifact of pre-existing trends. Any study should show that its comparison group was moving in parallel before the technology arrived.

## References

- Abadie, A. (2005). Semiparametric difference-in-differences estimators. *Review of Economic Studies*, 72(1), 1–19.
- Brynjolfsson, E., Chandar, B., & Chen, R. (2025). Canaries in the coal mine? Six facts about the recent employment effects of artificial intelligence. Stanford Digital Economy Lab working paper.
- Autor, D., Dube, A., & McGrew, A. (2023). The unexpected compression: Competition at work in the low wage labor market. NBER Working Paper 31010.
- Felten, E., Raj, M., & Seamans, R. (2021). Occupational, industry, and geographic exposure to artificial intelligence: A novel dataset and its potential uses. *Strategic Management Journal*, 42(12), 2195–2217.
- Felten, E., Raj, M., & Seamans, R. (2023). How will language modelers like ChatGPT affect occupations and industries? arXiv:2303.01157.
- Gimbel, M., Kinder, M., Kendall, J., & Lee, M. (2025). Evaluating the impact of AI on the labor market: Current state of affairs. The Budget Lab at Yale.
- Hui, X., Reshef, O., & Zhou, L. (2024). The short-term effects of generative artificial intelligence on employment: Evidence from an online labor market. *Organization Science*.
- Humlum, A., & Vestergaard, E. (2025). Still waters, rapid currents: Early labor market transformation under generative AI. NBER Working Paper 33777.
- Sant'Anna, P. H. C., & Zhao, J. (2020). Doubly robust difference-in-differences estimators. *Journal of Econometrics*, 219(1), 101–122.
- U.S. Bureau of Labor Statistics. Occupational Employment and Wage Statistics, May 2019–May 2025; MB3 research estimates by state and industry, May 2019 and May 2020.
