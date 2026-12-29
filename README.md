# Did ChatGPT change jobs or pay in AI-exposed occupations?

A difference-in-differences study of 748 U.S. occupations, May 2019–2025, using BLS Occupational Employment and Wage Statistics and the Felten–Raj–Seamans AI exposure index. It comes with an interactive app for re-running the analysis under different assumptions.

[![Test status](https://github.com/ingriddy1017/AI-exposure-labor/actions/workflows/ci.yml/badge.svg)](https://github.com/ingriddy1017/AI-exposure-labor/actions/workflows/ci.yml)
**Live app:** https://ai-exposure-labor-znag6zyvcrzy6bcmodz3y7.streamlit.app/?y=median&trim=0.01 · **Full write-up:** [REPORT.md](REPORT.md) · **Notebook:** [notebooks/analysis.ipynb](notebooks/analysis.ipynb)

![Screenshot of the interactive app: a settings sidebar on the left; on the right the headline result for the preferred design (employment effect +1.9%, 95% confidence interval -1.0% to +4.9%, p = 0.191, pre-trend test passed) above an event-study chart](reports/figures/app_screenshot.png)

## Findings

| | Employment | Mean annual wage |
|---|---|---|
| Simple two-way fixed effects DiD | +6.9%\* (fails pre-trend test) | −3.1%\* (fails pre-trend test) |
| **IPW-reweighted DiD (preferred)** | **+1.9%** [−1.0, +4.9] | **−1.9%\*** [−2.9, −1.0] |
| Same, bootstrap interval (re-estimates the weights) | [−1.2, +4.6] | [−5.0, −1.1]\* |
| Same, placebo release date in 2021 | +0.4% [−2.6, +3.6] | −1.8% [−4.1, +0.6] |
| Alternative: exposure-group linear trend | −3.7%\* [−6.6, −0.7] | −0.1% [−1.4, +1.2] |
| Permutation p-value (500 reshuffles) | 0.06 | 0.002 |

<sub>\* 95% CI excludes zero. Standard errors clustered by occupation unless noted. Effects are relative to comparable, less-exposed occupations.</sub>

1. **The naive comparison is misleading.** Exposed occupations were already gaining employment on everyone else by about 3% a year in 2019–22. A simple DiD reads that trend as a ChatGPT effect, and it finds the same "effect" for a fake 2021 release.
2. **Reweighting fixes the comparison group.** Comparison occupations are reweighted by inverse probability of exposure, estimated on 2019 pay and size and 2019–21 growth only. The weights match 2019–21 by construction, so the real test is 2021→22, which they never saw: the gap stays flat (p = 0.14 for employment, 0.99 for wages).
3. **No detectable employment effect** through May 2025. Relative losses larger than about 1% are ruled out. Weighting occupations by size gives −2.3%, still not significant.
4. **Relative wages fell about 2%**, opening in 2024–25. The interval stays below zero with SOC minor-group clustering, a bootstrap, and employment weights. Within job families, the decline grows with exposure.
5. **Two caveats.**
   - An exposure-group linear trend, fitted on 2019–22 only, also passes its pre-trend test, and it finds no wage effect and a small employment decline. Which counterfactual is right is a judgment the data cannot settle.
   - A placebo that matches only on pre-2021 data finds a wage gap of similar size in 2021–22, during the post-COVID wage compression. Coincident shocks to white-collar work can't be ruled out either. See [REPORT.md § Limitations](REPORT.md#limitations).
6. **The 2021 change in BLS's estimation method doesn't drive the wage result.** On the 547 occupations where BLS's research estimates on the new (MB3) method can be added up reliably, the switch moves 2019–20 mean wages by under 1% at the median, equally for exposed and comparison occupations. The reweighted wage effect is −2.4% [−3.8, −0.9] with 2019–20 wages on the new method vs. −2.2% [−3.6, −0.7] with official data on the same occupations.
7. **Consistent with other studies.** Danish administrative data (Humlum & Vestergaard, NBER 2025) and the Yale Budget Lab (2025) find little change at the occupation level so far. Payroll data (Brynjolfsson, Chandar & Chen, 2025) show losses concentrated among 22- to 25-year-olds, which occupation totals can't see. See [REPORT.md § Related evidence](REPORT.md#related-evidence).

![Event study, two panels. Employment: the simple DiD gap climbs steadily from -8% in 2019 to +4% in 2025, already rising before ChatGPT (pre-trend p = 0.000), while the reweighted gap stays within about 2 points of zero throughout. Mean annual wage: the reweighted gap is flat near zero before 2022 (pre-trend p = 0.85; held-out 2021 p = 0.99), then falls to about -2.4% by 2024-25](reports/figures/event_study.png)

## The interactive app

`app/streamlit_app.py` re-estimates everything live (each regression takes about 7 ms). In the sidebar you can choose:

- **Outcome:** employment, mean wage or median wage
- **Estimator:** IPW-DiD, TWFE, job-family × year effects, or a group-specific linear trend
- **Who counts as exposed:** median, tercile or quarter split, or the continuous score
- **Exposure index:** the 2023 language-model AIOE or the 2021 general AIOE
- **Post-period start:** 2023 or 2024
- **Placebo:** a fake 2021 release date
- **Sample:** drop any job families, or weight occupations by 2019 employment
- **Standard errors:** clustered by occupation or by SOC minor group
- **Wage method:** official 2019–20 wages, or wages on BLS's post-2021 (MB3) method
- **IPW settings:** trimming, weight caps and the propensity-model covariates

Tabs show the event study, raw trends, dose-response by exposure quintile, covariate balance and overlap, estimates by job family, a 48-specification curve, a permutation test and cluster bootstrap, and an occupation explorer.

Every setting is saved in the URL, so a link such as `?y=wage&est=twfe` opens that exact view. A download button exports the current specification's settings, headline numbers and event study as a CSV. First-time visitors get a short guide with one-click presets (the preferred design, the naive comparison, the placebo, and the wage effect). The layout works on phones too.

**Accessibility.** The app is built to WCAG 2.2 AA:
- text contrast of at least 4.5:1, and control borders of at least 3:1;
- marker shapes, hatching and text labels alongside colour;
- every chart titled with a heading and backed by a "Show the numbers" table;
- visible focus rings and full keyboard operation;
- help icons and slider handles enlarged to at least 24 px;
- a named settings landmark;
- no motion when the system asks for reduced motion;
- a layout that reflows at 200% zoom.

An axe-core scan of all nine tabs, at desktop and phone widths, reports no violations.

## Repository layout

```
├── app/                    Streamlit app (+ method notes shown in the app)
├── data/
│   ├── raw/                BLS OEWS national files, AIOE indices, O*NET crosswalk (see data/README.md)
│   └── processed/panel.csv harmonized occupation × year panel (built by scripts/build_panel.py)
├── notebooks/analysis.ipynb  full narrative analysis
├── reports/                figures and results tables (built by scripts/make_figures.py)
├── scripts/                build_panel.py, make_figures.py
├── src/aiexposure/         data pipeline (data.py) and estimators (estimators.py)
├── tests/                  estimator validation against statsmodels, data checks, app smoke test
└── REPORT.md               technical write-up
```

## Methods in brief

- **Panel construction.** Detailed SOC occupations from seven May OEWS releases. The 30 hybrid codes BLS used during the 2018 SOC transition are kept consistent by aggregating their post-2020 components. This gives a balanced panel of 786 occupations, of which 748 have exposure scores; the 38 without are all residual "All Other" or "Miscellaneous" categories.
- **Treatment.** Exposure above the median of the language-modeling AIOE, interacted with the post-ChatGPT period (May 2023 onward).
- **Estimator.** A weighted two-way fixed-effects regression that absorbs occupation effects by demeaning, with CR1 cluster-robust standard errors. It matches `statsmodels` to numerical precision (tested) and runs about 300× faster.
- **Identification checks:**
  - an event study with a joint pre-trend Wald test (a linearity test for the trend design);
  - a placebo release date, with weights built only from data before it;
  - a held-out balance period (2021→22);
  - randomization inference and a cluster bootstrap;
  - SOC minor-group clustering and employment weighting;
  - a specification curve.
- **Method break.** BLS changed its OEWS estimation method (MB3) starting with May 2021. BLS's 2019–20 research estimates on the new method, published only by state × industry, are aggregated to a national wage check; employment can't be rebuilt from them because of suppressed cells (see [data/README.md](data/README.md)).

## Reproduce

```bash
pip install -r requirements-dev.txt
python scripts/build_panel.py        # raw files -> data/processed/panel.csv (+ MB3 wage adjustment)
python scripts/make_figures.py       # figures + tables in reports/
pytest                               # 39 tests
streamlit run app/streamlit_app.py   # the app
```

**Deploying the app:** push this repo to GitHub, then create an app on [Streamlit Community Cloud](https://share.streamlit.io) pointing to `app/streamlit_app.py`. It reads the committed `data/processed/panel.csv`, so no data download is needed.

## Data sources

- U.S. Bureau of Labor Statistics, [Occupational Employment and Wage Statistics](https://www.bls.gov/oes/tables.htm), national estimates, May 2019–2025.
- Felten, E., Raj, M. & Seamans, R. (2021). Occupational, industry, and geographic exposure to artificial intelligence. *Strategic Management Journal*, 42(12). Data: [AIOE-Data/AIOE](https://github.com/AIOE-Data/AIOE).
- Felten, E., Raj, M. & Seamans, R. (2023). How will language modelers like ChatGPT affect occupations and industries? arXiv:2303.01157.
- U.S. Bureau of Labor Statistics, [OEWS MB3 research estimates](https://www.bls.gov/oes/oes-mb3-methods.htm), May 2019 and 2020, by state and industry.
- National Center for O\*NET Development, [O\*NET-SOC 2010 to 2019 crosswalk](https://www.onetcenter.org/taxonomy/2019/walk.html) (CC BY 4.0).

Code is released under the MIT License.
