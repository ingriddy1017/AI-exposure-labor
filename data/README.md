# Data

| File | Source | Terms |
|---|---|---|
| `raw/oews/oesmYYnat.zip` (2019–2025) | U.S. Bureau of Labor Statistics, Occupational Employment and Wage Statistics, national estimates for May of each year: <https://www.bls.gov/oes/tables.htm> | U.S. government work, public domain |
| `raw/lm_aioe.xlsx` | Felten, Raj & Seamans (2023), Language Modeling AIOE and AIIE: <https://github.com/AIOE-Data/AIOE> | See the source repository; please cite the paper |
| `raw/aioe_appendix.xlsx` | Felten, Raj & Seamans (2021), AIOE data appendix: <https://github.com/AIOE-Data/AIOE> | See the source repository; please cite the paper |
| `raw/crosswalk/onet_2010_to_2019.csv` | National Center for O\*NET Development, O\*NET-SOC 2010 to 2019 crosswalk: <https://www.onetcenter.org/taxonomy/2019/walk.html> | CC BY 4.0 |
| `raw/mb3/mb3_YYYY_state_sector.csv.gz` (2019, 2020) | U.S. Bureau of Labor Statistics, OEWS MB3 research estimates by state and industry, May 2019 and May 2020: <https://www.bls.gov/oes/oes-mb3-methods.htm>. Extract of detailed occupations × state × NAICS sector (employment and mean wage), made by `scripts/extract_mb3.py` from the two downloaded workbooks (about 140 MB each, not committed) | U.S. government work, public domain |
| `processed/panel.csv` | Built by `scripts/build_panel.py` from the files above | Derived data |
| `processed/mb3_wage_adjustment.csv` | Built by `scripts/build_panel.py` from the MB3 extracts and the panel | Derived data |

BLS blocks scripted downloads, so the OEWS files were downloaded manually (the "National" XLSX zip for each May).

**Method break.** Starting with May 2021, BLS produces OEWS estimates with a new model-based method (MB3). The official May 2019 and 2020 files used in the panel come from the old method. BLS's research estimates for 2019–20 on the new method are published only by state × industry, with no national or all-industry rows, and about 19% of those cells have suppressed employment. Adding up the cells therefore recovers only 87% of national employment for the median occupation and under 35% for the worst 5%. Using these sums in the panel would create a false employment jump in 2021, so the panel keeps the official data, and the MB3 estimates are used for a wage check instead:

- `mb3_wage_adjustment.csv` gives, for each occupation and for 2019 and 2020, log(MB3 mean wage / official mean wage). The MB3 mean is employment-weighted over the 50 states + DC × 20 sectors cells that report both employment and a mean wage. `mb3_coverage` is the share of official employment those cells cover.
- The aggregate is reliable only where coverage is high: the adjustment's spread is about 0.03 above 85% coverage but 0.13 below 50%. `Spec(mb3_wages=True)` therefore uses it only for the 560 occupations (547 with an exposure score) whose cells cover at least 70% of employment in both years (`MB3_MIN_COVERAGE`).
- Employment and median wages cannot be put on the MB3 basis from these files.

To rebuild the extracts from the original workbooks: `python scripts/extract_mb3.py <folder with the .xlsx files>`.

## `processed/panel.csv`

One row per occupation × year (786 occupations × 7 years).

| Column | Meaning |
|---|---|
| `unit` | SOC 2018 code; 2019–20 hybrid codes are kept and later years aggregated to them |
| `year` | May reference year of the OEWS estimate |
| `title` | Occupation title (latest BLS title for the code) |
| `emp` | Employment |
| `a_mean`, `a_median` | Mean and median annual wage (nominal $); hybrid medians are employment-weighted approximations |
| `aioe_lm` | Language-modeling AI Occupational Exposure (2023). OEWS codes that combine several SOC occupations (e.g. 13-1020) take the mean of their parts. Missing for 38 occupations, all residual "All Other" or "Miscellaneous" categories |
| `aioe_gen` | General AIOE (2021) |
| `major`, `major_name` | SOC major group (first two digits) |

## `processed/mb3_wage_adjustment.csv`

One row per occupation × year (2019, 2020) where the MB3 mean wage could be computed.

| Column | Meaning |
|---|---|
| `unit`, `year` | As in the panel (post-2020 codes in the MB3 files are mapped to the hybrid units) |
| `mb3_log_wage_adj` | log(MB3 national mean wage / official mean wage) |
| `mb3_coverage` | Employment in MB3 cells reporting both employment and a mean wage, as a share of official employment |
