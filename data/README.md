# Data

| File | Source | Terms |
|---|---|---|
| `raw/oews/oesmYYnat.zip` (2019–2025) | U.S. Bureau of Labor Statistics, Occupational Employment and Wage Statistics, national estimates for May of each year: <https://www.bls.gov/oes/tables.htm> | U.S. government work, public domain |
| `raw/lm_aioe.xlsx` | Felten, Raj & Seamans (2023), Language Modeling AIOE and AIIE: <https://github.com/AIOE-Data/AIOE> | See the source repository; please cite the paper |
| `raw/aioe_appendix.xlsx` | Felten, Raj & Seamans (2021), AIOE data appendix: <https://github.com/AIOE-Data/AIOE> | See the source repository; please cite the paper |
| `raw/crosswalk/onet_2010_to_2019.csv` | National Center for O\*NET Development, O\*NET-SOC 2010 to 2019 crosswalk: <https://www.onetcenter.org/taxonomy/2019/walk.html> | CC BY 4.0 |
| `processed/panel.csv` | Built by `scripts/build_panel.py` from the files above | Derived data |

BLS blocks scripted downloads, so the OEWS files were downloaded manually (the "National" XLSX zip for each May).

## `processed/panel.csv`

One row per occupation × year (786 occupations × 7 years).

| Column | Meaning |
|---|---|
| `unit` | SOC 2018 code; 2019–20 hybrid codes are kept and later years aggregated to them |
| `year` | May reference year of the OEWS estimate |
| `title` | Occupation title (latest BLS title for the code) |
| `emp` | Employment |
| `a_mean`, `a_median` | Mean and median annual wage (nominal $); hybrid medians are employment-weighted approximations |
| `aioe_lm` | Language-modeling AI Occupational Exposure (2023); missing for 50 mostly "All Other" occupations |
| `aioe_gen` | General AIOE (2021) |
| `major`, `major_name` | SOC major group (first two digits) |
