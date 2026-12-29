## Data
- **Outcomes:** BLS Occupational Employment and Wage Statistics (OEWS), national estimates for each May, 2019–2025: employment and mean and median annual wages for detailed (6-digit SOC) occupations. The 30 "hybrid" codes BLS used during the 2019–20 SOC transition are kept intact by summing their post-2021 components, giving a balanced panel of 786 occupations.
- **Exposure:** Felten, Raj & Seamans' AI Occupational Exposure (AIOE). The **language-model** version (2023) measures overlap between an occupation's O\*NET abilities and what LLMs like ChatGPT do; the **general** version (2021) covers ten AI applications. Both are mapped from SOC 2010 to SOC 2018 with the O\*NET crosswalk. Twelve OEWS codes that combine several SOC occupations (e.g. 13-1020, buyers and purchasing agents) take the average of their parts. 748 occupations get a score; the 38 that don't are all residual "All Other" or "Miscellaneous" categories.

## Design
- **Two-way fixed effects DiD.** Occupation effects remove fixed differences (pay level, education, remote-work ability); year effects remove shocks common to all jobs (COVID, inflation).
- **The problem:** exposed occupations were already gaining employment on the rest by about 3% a year in 2019–22, so simple DiD fails its pre-trend test and finds an equally large "effect" of a fake 2021 release.
- **IPW-reweighted DiD (preferred).** A logit predicts exposure from 2019 pay (and its square), 2019 employment, and 2019–21 employment and pay growth. Comparison occupations are weighted by p/(1−p) so that they resemble exposed occupations before ChatGPT; scores outside [0.05, 0.95] are trimmed.
  - Because the weights match 2019–21 growth, the 2019–21 part of the pre-trend test passes partly by construction. The independent check is **2021→22**, which the weights never see; the headline help text reports its p-value.
  - In the **placebo**, the weights match 2019–20 growth only, so the fake 2021 release is tested on data the weights never saw.
- **Alternatives you can toggle:**
  - job-family × year effects (compare only within SOC major groups);
  - an exposure-group linear trend, fitted on the pre-release years only and extended forward; its pre-trend test asks whether the pre-release gaps lie on a straight line;
  - tercile/quarter splits and a continuous score, the general AIOE, and a 2024 start date;
  - weighting occupations by 2019 employment (the typical worker rather than the typical occupation);
  - clustering standard errors by SOC minor group (about 100 groups of related occupations) instead of by occupation;
  - putting 2019–20 mean wages on BLS's post-2021 estimation method (MB3), for the 547 occupations where that can be measured reliably.
- **Uncertainty.** Analytic standard errors treat the IPW weights as known. The bootstrap in the *Permutation & bootstrap* tab re-estimates the weights in every draw. For the wage effect its standard error is about twice the analytic one, but the interval (about −5.0% to −1.1%) still excludes zero.

## What the data can and cannot say
- **Descriptive:** exposed occupations kept adding jobs after 2022; their pay grew less than pay in comparable occupations in 2024–25.
- **Causal (with caveats):** in the reweighted and job-family designs, employment effects are small and statistically indistinguishable from zero, and relative wages fall by roughly 2%. The linear-trend design instead finds a small employment decline and no wage effect, so the wage conclusion depends on which counterfactual you believe. Shocks that hit the same white-collar jobs at the same time, such as interest-rate hikes, slowing white-collar hiring and tech layoffs, cannot be fully separated from ChatGPT.
- **Not predictive:** exposure measures what AI *could* do in a job, not what will happen.
- **Measurement:**
  - Each May estimate pools three years of surveys, so even 2025 only partly reflects the post-ChatGPT period.
  - BLS changed its estimation method (to "MB3") starting with May 2021, so the official 2019–20 figures use the old method. BLS's research estimates on the new method exist for 2019–20 only by state and industry. On the 547 occupations where they can be added up reliably, the switch moves 2019–20 mean wages by under 1% at the median, equally for exposed and comparison occupations, and the reweighted wage effect is −2.4% on the new method vs. −2.2% on the official data. Employment can't be checked this way.
  - Occupation totals can't see who is hired or displaced. Studies using payroll data find the decline concentrated among workers aged 22–25.
  - The index labels some jobs (e.g. registered nurses, retail salespersons) as highly exposed, which blurs the comparison toward zero.

## How this compares with other studies
- **Humlum & Vestergaard (2025, NBER w33777):** Danish administrative data on chatbot adoption find no effect on earnings or hours, ruling out effects larger than 2%.
- **Brynjolfsson, Chandar & Chen (2025, Stanford Digital Economy Lab):** ADP payroll data show employment of 22–25-year-olds in the most exposed jobs falling by about 13% relative to less-exposed jobs, mostly through fewer hires, with older workers unaffected. Occupation totals like OEWS can't see this.
- **Yale Budget Lab (Gimbel et al., 2025):** the occupational mix has shifted only slightly faster since ChatGPT than in earlier technology waves, and the shift began before its release.
- **Hui, Reshef & Zhou (2024):** on an online freelancing platform, freelancers in the most affected occupations, such as writing, lost about 2% of jobs and 5% of earnings after ChatGPT.

Code, tests and the full analysis: see the repository README.
