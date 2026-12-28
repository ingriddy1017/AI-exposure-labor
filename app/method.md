### Data
- **Outcomes:** BLS Occupational Employment and Wage Statistics (OEWS), national estimates for each May, 2019–2025: employment and mean and median annual wages for detailed (6-digit SOC) occupations. The 30 "hybrid" codes BLS used during the 2019–20 SOC transition are kept intact by summing their post-2021 components, giving a balanced panel of 786 occupations, 736 of which have an exposure score.
- **Exposure:** Felten, Raj & Seamans' AI Occupational Exposure (AIOE). The **language-model** version (2023) measures overlap between an occupation's O\*NET abilities and what LLMs like ChatGPT do; the **general** version (2021) covers ten AI applications. Both are mapped from SOC 2010 to SOC 2018 with the O\*NET crosswalk.

### Design
- **Two-way fixed effects DiD.** Occupation effects remove fixed differences (pay level, education, remote-work ability); year effects remove shocks common to all jobs (COVID, inflation). Standard errors are clustered by occupation.
- **The problem:** exposed occupations were already gaining employment on the rest by about 3% a year in 2019–22, so simple DiD fails its pre-trend test and finds an equally large "effect" of a fake 2021 release.
- **IPW-reweighted DiD (preferred).** A logit predicts exposure from 2019 pay (and its square), 2019 employment, and 2019–21 employment and pay growth. Comparison occupations are weighted by p/(1−p) so that they resemble exposed occupations before ChatGPT; scores outside [0.05, 0.95] are trimmed. 2021–22 growth is held out as an honesty check.
- **Alternatives you can toggle:** job-family × year effects (compare only within SOC major groups), an exposure-group linear trend (assume the 2019–22 gap would have kept growing), tercile/quarter splits and a continuous score, the general AIOE, and a 2024 start date.

### What the data can and cannot say
- **Descriptive:** exposed occupations kept adding jobs after 2022; their pay grew less than pay in comparable occupations in 2024–25.
- **Causal (with caveats):** in designs that pass the pre-trend test, employment effects are small and statistically indistinguishable from zero, and relative wages fall by roughly 2%. Shocks that hit the same white-collar jobs at the same time, such as interest-rate hikes, slowing white-collar hiring and tech layoffs, cannot be fully separated from ChatGPT.
- **Not predictive:** exposure measures what AI *could* do in a job, not what will happen.
- **Measurement:** each May estimate pools three years of surveys, so even 2025 only partly reflects the post-ChatGPT period; occupation totals can't see who is hired or displaced; the index labels some jobs (e.g. registered nurses, retail salespersons) as highly exposed, which blurs the comparison toward zero.

Code, tests and the full analysis: see the repository README.
