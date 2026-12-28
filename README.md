# Did ChatGPT change jobs or pay in AI-exposed occupations?

A difference-in-differences study of 736 U.S. occupations, May 2019–2025, using BLS Occupational Employment and Wage Statistics and the Felten–Raj–Seamans AI exposure index. It comes with an interactive app for re-running the analysis under different assumptions.

[![Test status](https://github.com/ingriddy1017/AI-exposure-labor/actions/workflows/ci.yml/badge.svg)](https://github.com/ingriddy1017/AI-exposure-labor/actions/workflows/ci.yml)
**Live app:** https://ai-exposure-labor-znag6zyvcrzy6bcmodz3y7.streamlit.app/?y=median&trim=0.01 · **Full write-up:** [REPORT.md](REPORT.md) · **Notebook:** [notebooks/analysis.ipynb](notebooks/analysis.ipynb)

![Screenshot of the interactive app: a settings sidebar on the left; on the right the headline result for the preferred design (employment effect +1.6%, 95% confidence interval -1.3% to +4.6%, p = 0.290, pre-trend test passed) above an event-study chart](reports/figures/app_screenshot.png)

## Findings

| | Employment | Mean annual wage |
|---|---|---|
| Simple two-way fixed effects DiD | +6.6%\* (fails pre-trend test) | −3.2%\* (fails pre-trend test) |
| **IPW-reweighted DiD (preferred)** | **+1.6%** [−1.3, +4.6] | **−1.9%\*** [−2.9, −1.0] |
| Same design, placebo release date in 2021 | +0.6% [−2.4, +3.6] | −0.2% [−1.4, +1.0] |
| Permutation p-value (500 reshuffles) | 0.14 | < 0.002 |

<sub>\* 95% CI excludes zero. Standard errors clustered by occupation. Effects are relative to comparable, less-exposed occupations.</sub>

1. **The naive comparison is misleading.** Exposed occupations were already gaining employment on everyone else by about 3% a year in 2019–22. A simple DiD reads that trend as a ChatGPT effect, and it finds the same "effect" for a fake 2021 release.
2. **Reweighting fixes the comparison group.** Comparison occupations are reweighted by inverse probability of exposure, estimated on 2019 pay and size and 2019–21 growth only. After that, pre-trends are flat (p = 0.18 and 0.85). Pay growth in 2021→22, which was held out of the model, matches exactly (5.0% vs. 5.0%).
3. **No detectable employment effect** through May 2025. Losses larger than about 1.3% are ruled out.
4. **Relative wages fell about 2%**, opening in 2024–25. Across 48 specifications, all 18 that pass the pre-trend test give a negative wage estimate (−1.9% to −6.4%). Within job families, the decline grows with exposure.
5. **Caveat:** the wage result disappears if you instead assume the 2019–22 relative trend would have continued linearly. Coincident shocks to white-collar work (rate hikes, the hiring slowdown, tech layoffs) can't be fully ruled out. See [REPORT.md § Limitations](REPORT.md#limitations).

![Event study, two panels. Employment: the simple DiD gap climbs steadily from -8% in 2019 to +4% in 2025, already rising before ChatGPT (pre-trend p = 0.000), while the reweighted gap stays within about 2 points of zero throughout. Mean annual wage: the reweighted gap is flat near zero before 2022 (pre-trend p = 0.85), then falls to about -2.4% by 2024-25](reports/figures/event_study.png)

## The interactive app

`app/streamlit_app.py` re-estimates everything live (each regression takes about 7 ms). In the sidebar you can choose:

- **Outcome:** employment, mean wage or median wage
- **Estimator:** IPW-DiD, TWFE, job-family × year effects, or a group-specific linear trend
- **Who counts as exposed:** median, tercile or quarter split, or the continuous score
- **Exposure index:** the 2023 language-model AIOE or the 2021 general AIOE
- **Post-period start:** 2023 or 2024
- **Placebo:** a fake 2021 release date
- **Sample:** drop any job families
- **IPW settings:** trimming, weight caps and the propensity-model covariates

Tabs show the event study, raw trends, dose-response by exposure quintile, covariate balance and overlap, estimates by job family, a 48-specification curve, a permutation test, and an occupation explorer.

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

- **Panel construction.** Detailed SOC occupations from seven May OEWS releases. The 30 hybrid codes BLS used during the 2018 SOC transition are kept consistent by aggregating their post-2020 components. This gives a balanced panel of 786 occupations, of which 736 have exposure scores.
- **Treatment.** Exposure above the median of the language-modeling AIOE, interacted with the post-ChatGPT period (May 2023 onward).
- **Estimator.** A weighted two-way fixed-effects regression that absorbs occupation effects by demeaning, with CR1 cluster-robust standard errors. It matches `statsmodels` to numerical precision (tested) and runs about 300× faster.
- **Identification checks:**
  - an event study with a joint pre-trend Wald test;
  - placebo release dates;
  - a held-out balance period;
  - randomization inference;
  - a specification curve.

## Reproduce

```bash
pip install -r requirements-dev.txt
python scripts/build_panel.py        # raw files -> data/processed/panel.csv
python scripts/make_figures.py       # figures + tables in reports/
pytest                               # 24 tests
streamlit run app/streamlit_app.py   # the app
```

**Deploying the app:** push this repo to GitHub, then create an app on [Streamlit Community Cloud](https://share.streamlit.io) pointing to `app/streamlit_app.py`. It reads the committed `data/processed/panel.csv`, so no data download is needed.

## Data sources

- U.S. Bureau of Labor Statistics, [Occupational Employment and Wage Statistics](https://www.bls.gov/oes/tables.htm), national estimates, May 2019–2025.
- Felten, E., Raj, M. & Seamans, R. (2021). Occupational, industry, and geographic exposure to artificial intelligence. *Strategic Management Journal*, 42(12). Data: [AIOE-Data/AIOE](https://github.com/AIOE-Data/AIOE).
- Felten, E., Raj, M. & Seamans, R. (2023). How will language modelers like ChatGPT affect occupations and industries? arXiv:2303.01157.
- National Center for O\*NET Development, [O\*NET-SOC 2010 to 2019 crosswalk](https://www.onetcenter.org/taxonomy/2019/walk.html) (CC BY 4.0).

Code is released under the MIT License.
