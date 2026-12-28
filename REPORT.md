# ChatGPT and the Occupational Labor Market: Evidence from a Reweighted Difference-in-Differences Design

## Summary

ChatGPT's public release on November 30, 2022 prompted forecasts of large job losses in writing-, analysis- and communication-intensive work. This study asks whether occupations highly exposed to language-model AI saw different employment or wage growth afterward than comparable, less-exposed occupations. It uses a balanced panel of 736 detailed U.S. occupations observed each May from 2019 to 2025.

A simple difference-in-differences comparison suggests exposed occupations *gained* 6.6% in employment. That estimate does not hold up: the two groups were diverging well before ChatGPT, and the same design finds an equally large effect for a fictitious 2021 release. After reweighting comparison occupations to match exposed ones on pre-2022 pay and growth, the pre-trends disappear and the design passes its placebo test. With this design:

- employment shows **no detectable effect** (+1.6%, 95% CI −1.3% to +4.6%);
- **relative wages fell about 1.9%** (−2.9% to −1.0%), with the gap opening in 2024–25.

The wage result is robust to most specification choices but not to extrapolating pre-2022 linear trends, and coincident shocks to white-collar work cannot be ruled out.

## 1. Data

**Outcomes.** BLS Occupational Employment and Wage Statistics (OEWS), national cross-industry estimates for May 2019 through May 2025. Each estimate gives employment, mean annual wage, and median annual wage for each detailed (6-digit SOC) occupation. BLS suppression codes (`*`, `**`) and top-coding markers (`#`) are treated as missing.

**SOC harmonization.** BLS phased in the 2018 SOC across these years. In May 2019 and 2020 it published 30 "hybrid" codes that combine occupations reported separately from 2021. Example: 15-1256 covers software developers and software quality-assurance testers. Separate codes are aggregated back to the hybrid definitions for 2021–2025:
- employment is summed;
- wages are employment-weighted (exact for means, an approximation for medians);
- a unit-year is missing if any component is missing.

Without this step, several large, highly exposed occupations would appear to vanish in 2021. Keeping occupations with employment reported in all seven years gives a balanced panel of 786 units and 5,502 occupation-years.

**Exposure.** The treatment variable is the Language-Modeling AI Occupational Exposure index of Felten, Raj & Seamans (2023). It scores how strongly an occupation's O\*NET abilities overlap with what language models can do. Their original 2021 AIOE, which covers ten AI applications, serves as a robustness check (correlation 0.98 across occupations). Both indices use SOC 2010 codes. They are mapped to SOC 2018 with the O\*NET 2010→2019 crosswalk, averaging when several 2010 codes map into one 2018 code; hybrid units take the 2021-employment-weighted average of their components. 736 occupations receive a score; the 50 that don't are mostly residual "All Other" categories.

**Treatment.** In the main specification, an occupation is *exposed* if its LM-AIOE score is above the median (368 vs. 368 occupations). The post period starts with the May 2023 survey.

## 2. Why a naive comparison fails

Exposed occupations differ sharply from the rest before ChatGPT:
- they paid $78,400 on average in 2019, versus $47,600;
- 79% were in office or professional job families, versus 10%.

Occupation fixed effects absorb level differences like these. The real problem is that the two groups were on **different trajectories**:
- from 2019 to 2021, exposed occupations lost 5.2 log points of employment, versus 12.3 for the comparison group;
- the comparison group's pay grew faster (6.5 vs. 4.7 log points).

The first pattern reflects COVID-era job losses that hit in-person, low-exposure work hardest. The second reflects the compression of the wage distribution during the 2021–23 tight labor market.

An event study of the simple two-way fixed-effects (TWFE) DiD makes this explicit. The exposed–comparison employment gap rises almost linearly: −8.4% (2019), −4.7% (2020), −1.7% (2021), 0 (2022). The joint test that the three pre-period coefficients are zero is rejected (p < 0.001) for both outcomes. The post-2022 coefficients simply continue the line.

A placebo confirms the problem. Restricting to 2019–2022 and pretending ChatGPT arrived in 2021, the simple design finds +6.1% for employment and −1.9% for wages, both highly significant, in a period when nothing happened.

## 3. Design: IPW-reweighted difference-in-differences

The design keeps the DiD structure but changes the comparison group (Abadie 2005; Sant'Anna & Zhao 2020 discuss doubly robust variants).

1. **Propensity model.** A logit of exposure on pre-ChatGPT characteristics only:
   - 2019 log pay and its square;
   - 2019 log employment;
   - 2019→21 employment growth;
   - 2019→21 pay growth.
2. **Weights.** Exposed occupations receive weight 1. Comparison occupations receive $\hat p/(1-\hat p)$, the weight that targets the average effect on the treated (ATT).
3. **Trimming.** Occupations with $\hat p \notin [0.05, 0.95]$ are dropped, leaving 697 (336 exposed, 361 comparison) of the 732 with complete covariates.
4. **Estimation.** The weighted regression is
   $\log Y_{ot} = \alpha_o + \lambda_t + \beta\,(\text{Exposed}_o \times \text{Post}_t) + \varepsilon_{ot}$,
   with standard errors clustered by occupation. The event-study version replaces $\text{Post}_t$ with year indicators (2022 omitted).

**Held-out validation.** Growth from 2021 to 2022 is deliberately excluded from the propensity model. Balance on this period is therefore evidence about the design, not a mechanical consequence of it.

| Pre-period characteristic | Exposed | Comparison, raw | Comparison, weighted | Std. diff. raw → weighted |
|---|---|---|---|---|
| 2019 pay (log) | 11.10 | 10.69 | 10.95 | 1.18 → 0.43 |
| 2019 employment (log) | 10.95 | 10.69 | 11.09 | 0.17 → −0.09 |
| Employment growth 2019→21 | −0.057 | −0.122 | −0.063 | 0.34 → 0.03 |
| Pay growth 2019→21 | 0.046 | 0.064 | 0.047 | −0.39 → −0.03 |
| *Employment growth 2021→22 (held out)* | 0.043 | 0.029 | 0.031 | 0.12 → 0.10 |
| *Pay growth 2021→22 (held out)* | 0.050 | 0.056 | 0.050 | −0.09 → −0.00 |

Reweighting balances both growth measures and, out of sample, 2021→22 pay growth. It leaves a moderate 2019 pay-level gap and a small gap in held-out employment growth, both discussed under limitations.

**Implementation.** The regression absorbs occupation effects by within-occupation demeaning. This is valid because the weights are constant within occupation. Standard errors use the CR1 cluster-robust formula with the same finite-sample correction as `statsmodels`, whose dummy-variable estimates the code reproduces to machine precision (`tests/test_estimators.py`). The fast implementation, about 7 ms per regression, is what makes the permutation tests and the interactive app practical.

## 4. Results

![Event study, two panels. Employment: the simple DiD gap climbs steadily from -8% in 2019 to +4% in 2025, already rising before ChatGPT (pre-trend p = 0.000), while the reweighted gap stays within about 2 points of zero throughout. Mean annual wage: the reweighted gap is flat near zero before 2022 (pre-trend p = 0.85), then falls to about -2.4% by 2024-25](reports/figures/event_study.png)

With reweighting, the pre-period coefficients are small and jointly insignificant: employment p = 0.18, mean wages p = 0.85.

**Employment.** The pooled estimate is +1.6% (95% CI −1.3% to +4.6%, p = 0.29), and the year-by-year estimates are flat after 2022 (+0.6%, +0.8%, +0.7%). Employment declines larger than about 1.3% relative to comparable occupations are ruled out.

**Wages.**
- Mean annual wages in exposed occupations fell 1.9% relative to comparable occupations (95% CI −2.9% to −1.0%); median wages fell 1.6% (−2.7% to −0.6%).
- The gap is negligible in May 2023 (−0.6%, n.s.) and about −2.4% in both 2024 and 2025.
- This timing is what the data structure predicts for a real effect. Each May OEWS estimate pools six semiannual survey panels collected over three years, so May 2023 mostly reflects pre-ChatGPT responses and May 2024–25 increasingly reflect post-release ones.

![Raw trends, indexed to May 2022 = 100. Employment: exposed and reweighted comparison occupations move together before 2022 and end within one point of each other; the unweighted comparison group falls sharply before 2021. Mean wage: the groups track each other until 2022, then exposed wages grow more slowly (about 110 vs. 113 by 2025)](reports/figures/raw_trends.png)

## 5. Robustness

Each row changes one element of the preferred specification (\* = 95% CI excludes zero):

| Specification | Employment | Emp. pre-trend p | Mean wage | Wage pre-trend p | Median wage |
|---|---|---|---|---|---|
| Simple TWFE DiD | +6.6* [+3.9, +9.5] | <0.01 | −3.2* [−3.9, −2.4] | <0.01 | −3.2* [−4.0, −2.3] |
| **IPW-reweighted DiD (preferred)** | +1.6 [−1.3, +4.6] | 0.18 | −1.9* [−2.9, −1.0] | 0.85 | −1.6* [−2.7, −0.6] |
| Placebo 2021, simple DiD | +6.1* [+3.3, +9.1] | <0.01 | −1.9* [−2.8, −1.0] | <0.01 | −2.7* [−3.6, −1.7] |
| Placebo 2021, IPW DiD | +0.6 [−2.4, +3.6] | 0.24 | −0.2 [−1.4, +1.0] | 0.88 | −0.4 [−1.7, +0.9] |
| IPW, post period starts 2024 | +1.4 [−1.5, +4.4] | 0.18 | −2.4* [−3.2, −1.5] | 0.85 | −1.8* [−2.8, −0.8] |
| IPW, general AIOE (2021) | +1.2 [−1.6, +4.0] | 0.12 | −2.3* [−3.6, −1.0] | 0.44 | −1.6* [−2.8, −0.4] |
| IPW, drop computer & math | +1.5 [−1.3, +4.3] | 0.37 | −2.6* [−4.2, −1.0] | 0.68 | −1.6* [−2.7, −0.6] |
| IPW, weights capped at 99th pct | +1.8 [−1.0, +4.7] | 0.17 | −2.0* [−2.9, −1.0] | 0.86 | −1.7* [−2.7, −0.7] |
| IPW, trim [0.10, 0.90] | +0.8 [−2.2, +4.0] | 0.26 | −1.7* [−2.7, −0.7] | 0.79 | −1.5* [−2.5, −0.4] |
| IPW, match on pay level only | +3.6* [+0.4, +7.0] | 0.09 | −2.3* [−4.5, −0.0] | 0.07 | −0.9 [−2.9, +1.1] |
| Job-family × year effects | +1.2 [−2.5, +5.0] | 0.26 | −2.7* [−4.4, −1.1] | 0.47 | −1.8* [−3.5, −0.1] |
| Job-family × year, continuous score (per SD) | +0.6 [−2.0, +3.3] | 0.34 | −1.7* [−2.8, −0.6] | 0.31 | −0.9* [−1.8, −0.1] |
| Exposure-group linear trend | −2.4* [−4.5, −0.2] | <0.01 | +0.0 [−0.9, +0.9] | <0.01 | +0.6 [−0.5, +1.8] |

**Placebo.** The reweighted design finds nothing for a fake 2021 release, whereas the simple design finds large spurious effects.

**Tech-sector shocks.** The 2022–23 tech layoffs and the 2022 change requiring software R&D costs to be amortized (IRC §174) are the most obvious confounders. Dropping all computer and mathematical occupations, with the propensity model re-estimated, leaves both results intact.

**Matching variables.** Weighting on pay level alone fails the pre-trend test (p = 0.09 and 0.07) and produces a spurious employment gain. Matching on pre-period *growth* is what makes the design credible.

**A different identification strategy.** Comparing exposed and less-exposed occupations only *within* the same SOC major group (major group × year effects, no weights) also passes the pre-trend test. It finds no employment effect and a 2.7% wage decline.

**The dissenting specification.** Giving the exposed group its own linear trend yields −2.4% for employment and no wage effect. This specification assumes the 2019–22 divergence would have continued in a straight line. That is hard to defend: the divergence was driven by the COVID shock and recovery and by an unusual period of wage compression, neither of which had reason to continue at the same pace. The reweighted design does not need this assumption and passes the held-out and placebo checks, so it is preferred. Still, the wage conclusion depends on that choice.

**Specification curve.** The curve covers 48 specifications per outcome:
- exposure index (2) × treatment split (median, tercile, quarter) × estimator (4) × post-period start (2);
- 18 wage specifications pass the pre-trend test (p > 0.10), and **all 18 estimates are negative** (−1.9% to −6.4%; 12 significant);
- of the 20 passing employment specifications, only one is significant, from a noisy quarter split within job families.

![Specification curves of 48 estimates each, sorted from smallest to largest, with marker shape and colour showing the estimator and hollow markers failing the pre-trend test. Employment estimates straddle zero, and the large positive ones all come from the simple DiD, which fails the pre-trend test. Wage estimates that pass the pre-trend test are all negative, between about -2% and -6%](reports/figures/specification_curve.png)

**Randomization inference.** Treatment status is reshuffled across occupations 500 times, and the full design, including the propensity model, is re-estimated each time:
- employment: 13.8% of placebo assignments produce an effect as large as the actual one (p = 0.14);
- wages: none do (p < 0.002), and the 95th percentile of placebo wage effects in absolute value is 0.7%.

**Dose-response.** Within job families, wage effects grow with exposure: about −1%, −2%, −4% and −4% for the second through fifth quintiles relative to the least-exposed fifth. Employment is flat across quintiles. Individual quintile intervals are wide.

![Dose-response by exposure quintile relative to the least-exposed fifth. Employment effects are near zero in every quintile, with wide intervals. Wage effects grow more negative with exposure: about -0.8% in Q2, -2.2% in Q3 and -3.9% in Q4 and Q5](reports/figures/dose_response.png)

## Limitations

1. **Coincident shocks.** Monetary tightening in 2022–23, the post-2021 cooling of white-collar hiring, and return-to-office policies all hit well-paid office occupations around the time ChatGPT was released. Reweighting on pre-period pay and growth makes the comparison group resemble exposed occupations on these margins, but it cannot rule out a shock targeted at exposed occupations specifically. If such shocks depressed exposed occupations' pay, the wage estimate overstates ChatGPT's contribution.
2. **Residual imbalance.** After weighting, exposed occupations still paid more in 2019 (standardized difference 0.43), and held-out 2021→22 employment growth differs slightly (0.10). Reweighting only adjusts for observed characteristics.
3. **Functional-form dependence.** The linear-trend specification reaches a different wage conclusion. The evidence favors the reweighted design, but this is a judgment about counterfactual trends that the data cannot settle.
4. **Measurement.**
   - OEWS pools three years of survey panels, which delays and dilutes any effect; even May 2025 only partly reflects the post-ChatGPT period.
   - Occupation totals miss reallocation within occupations, such as fewer entry-level hires offset by retained incumbents.
   - The exposure index measures *potential* overlap with AI capabilities, not adoption. It classifies some large occupations (registered nurses, retail salespersons) as highly exposed, which likely biases estimates toward zero.
5. **Horizon.** Two and a half years of post-period data, some of it pooled with pre-period responses, is early for a general-purpose technology.

**Claims, by type.**
- *Descriptive:* exposed occupations' employment rose 5.3% between May 2022 and May 2025, and their wages grew about 2 percentage points less than comparable occupations' in 2024–25.
- *Causal (conditional on the reweighted design):* no employment effect through May 2025; a modest negative relative wage effect.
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
- Autor, D., Dube, A., & McGrew, A. (2023). The unexpected compression: Competition at work in the low wage labor market. NBER Working Paper 31010.
- Felten, E., Raj, M., & Seamans, R. (2021). Occupational, industry, and geographic exposure to artificial intelligence: A novel dataset and its potential uses. *Strategic Management Journal*, 42(12), 2195–2217.
- Felten, E., Raj, M., & Seamans, R. (2023). How will language modelers like ChatGPT affect occupations and industries? arXiv:2303.01157.
- Sant'Anna, P. H. C., & Zhao, J. (2020). Doubly robust difference-in-differences estimators. *Journal of Econometrics*, 219(1), 101–122.
- U.S. Bureau of Labor Statistics. Occupational Employment and Wage Statistics, May 2019–May 2025.
