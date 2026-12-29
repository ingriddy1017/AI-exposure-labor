"""Build the occupation-by-year panel from raw BLS OEWS files and the Felten-Raj-Seamans exposure indices.

Pipeline
--------
1. Read the national OEWS file for each May, 2019-2025, keeping detailed (6-digit SOC) occupations.
2. Harmonize SOC codes. In 2019-2020 BLS published 30 "hybrid" codes that combine occupations split
   apart from 2021 on. Later years are aggregated back to the hybrid definition (employment summed,
   wages employment-weighted) so every unit means the same thing in every year.
3. Keep a balanced panel: units with employment reported in all seven years.
4. Attach two exposure scores, both published on SOC 2010 codes and mapped to SOC 2018 with the
   O*NET 2010->2019 crosswalk (combined OEWS codes take the mean of their components, see
   ``OEWS_COMPONENTS``):
     * ``aioe_lm``  - Language-Modeling AIOE (Felten, Raj & Seamans 2023), exposure to LLMs like ChatGPT
     * ``aioe_gen`` - the original, general AIOE (Felten, Raj & Seamans 2021)
5. Separately, measure the May 2021 method break for wages (:func:`mb3_wage_adjustment`). BLS switched OEWS
   to a model-based method (MB3) in May 2021, so the official 2019-20 estimates use the old method. BLS's MB3
   research estimates for 2019-20 exist only by state x industry; aggregating their non-suppressed cells
   gives each occupation's 2019-20 mean wage on the new method, which is reliable where those cells
   cover most of the occupation's employment (``MB3_MIN_COVERAGE``). Employment cannot be rebuilt this way
   (suppressed cells hold about 13% of the median occupation's employment), so only wages get the check.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed" / "panel.csv"
MB3_ADJ = ROOT / "data" / "processed" / "mb3_wage_adjustment.csv"
MB3_MIN_COVERAGE = 0.7                 # below this the MB3 aggregate is too noisy to use (see REPORT.md)
TERRITORIES = {"66", "72", "78"}       # Guam, Puerto Rico, Virgin Islands: outside the national OEWS totals
YEARS = list(range(2019, 2026))

# combined code used in 2019-2020  ->  the separate codes used from 2021 on (matched on BLS titles)
HYBRID = {
    "11-2030": ["11-2032", "11-2033"],
    "11-3010": ["11-3012", "11-3013"],
    "11-9198": ["11-9072", "11-9179", "11-9199"],
    "13-1198": ["13-1082", "13-1199"],
    "13-2098": ["13-2051", "13-2054", "13-2099"],
    "15-1245": ["15-1242", "15-1243"],
    "15-1256": ["15-1252", "15-1253"],
    "15-1257": ["15-1254", "15-1255"],
    "15-2098": ["15-2051", "15-2099"],
    "17-3098": ["17-3028", "17-3029"],
    "19-3031": ["19-3033", "19-3034"],
    "19-4010": ["19-4012", "19-4013"],
    "19-4045": ["19-4043", "19-4044"],
    "25-3097": ["25-3041", "25-3099"],
    "27-2090": ["27-2091", "27-2099"],
    "27-4098": ["27-4015", "27-4099"],
    "29-1228": ["29-1212", "29-1213", "29-1214", "29-1217", "29-1222", "29-1224", "29-1229", "29-1241"],
    "29-1248": ["29-1242", "29-1243", "29-1249"],
    "29-1298": ["29-1291", "29-1299"],
    "29-2040": ["29-2042", "29-2043"],
    "29-2098": ["29-2036", "29-2072", "29-2099"],
    "29-9098": ["29-9021", "29-9093", "29-9099"],
    "33-1090": ["33-1091", "33-1099"],
    "33-9098": ["33-9094", "33-9099"],
    "39-1098": ["39-1014", "39-1022"],
    "39-9098": ["39-4012", "39-9099"],
    "47-5097": ["47-5023", "47-5032"],
    "47-5098": ["47-5049", "47-5099"],
    "53-3058": ["53-3051", "53-3053", "53-3054"],
    "53-6098": ["53-6032", "53-6099"],
}

# OEWS publishes some occupations as a combination of SOC 2018 detailed codes (e.g. 31-1120 = home health
# aides + personal care aides), or keeps a code that O*NET splits differently. The O*NET crosswalk has no row
# for these combined codes, so they get the mean score of their components (codes as named in the crosswalk).
# Unmapped, they would silently lose their exposure score, and several are very large occupations.
OEWS_COMPONENTS = {
    "13-1020": ["13-1021", "13-1022", "13-1023"],              # buyers and purchasing agents
    "13-2020": ["13-2022", "13-2023"],                         # property appraisers and assessors
    "21-1018": ["21-1011", "21-1014"],                         # substance abuse, behavioral and mental health counselors
    "25-2052": ["25-2055", "25-2056"],                         # special education teachers, kindergarten & elementary
    "25-9045": ["25-9042", "25-9043", "25-9049"],              # teaching assistants, except postsecondary
    "29-2010": ["29-2011", "29-2012"],                         # clinical laboratory technologists and technicians
    "31-1120": ["31-1121", "31-1122"],                         # home health and personal care aides
    "39-7010": ["39-7011", "39-7012"],                         # tour and travel guides
    "47-4090": ["47-4091", "47-4099"],                         # miscellaneous construction and related workers
    "51-2028": ["51-2022", "51-2023"],                         # electrical, electronic & electromechanical assemblers
    "51-2090": ["51-2092", "51-2099"],                         # miscellaneous assemblers and fabricators
    "53-1047": ["53-1042", "53-1043", "53-1044", "53-1049"],   # first-line supervisors, transportation & moving
}

MAJOR_GROUPS = {
    "11": "Management", "13": "Business & financial", "15": "Computer & math",
    "17": "Architecture & engineering", "19": "Life, physical & social science",
    "21": "Community & social service", "23": "Legal", "25": "Education & library",
    "27": "Arts, design, media", "29": "Healthcare practitioners", "31": "Healthcare support",
    "33": "Protective service", "35": "Food preparation & serving", "37": "Building & grounds",
    "39": "Personal care & service", "41": "Sales", "43": "Office & admin support",
    "45": "Farming, fishing, forestry", "47": "Construction & extraction",
    "49": "Installation & repair", "51": "Production", "53": "Transportation & moving",
}


def load_oews_year(year: int, raw: Path = RAW) -> pd.DataFrame:
    """Detailed occupations from one May national OEWS file. BLS symbols (*, **, #) become NaN."""
    with zipfile.ZipFile(raw / "oews" / f"oesm{str(year)[2:]}nat.zip") as z:
        name = next(n for n in z.namelist() if n.endswith(".xlsx"))
        df = pd.read_excel(z.open(name), dtype=str)
    df.columns = df.columns.str.lower()
    df = df[df["o_group"] == "detailed"]
    out = df[["occ_code", "occ_title", "tot_emp", "a_mean", "a_median"]].copy()
    for c in ["tot_emp", "a_mean", "a_median"]:
        out[c] = pd.to_numeric(out[c].str.replace(",", ""), errors="coerce")
    out["year"] = year
    return out


def harmonize(oews: pd.DataFrame) -> pd.DataFrame:
    """Aggregate post-2020 codes to the 2019-2020 hybrid definitions; one row per unit-year.

    A unit-year value is missing if any component is missing (no partial sums)."""
    oews = oews.copy()
    child_to_unit = {child: unit for unit, kids in HYBRID.items() for child in kids}
    oews["unit"] = oews["occ_code"].map(child_to_unit).fillna(oews["occ_code"])
    oews["w_mean"] = oews["a_mean"] * oews["tot_emp"]
    oews["w_median"] = oews["a_median"] * oews["tot_emp"]
    g = oews.groupby(["unit", "year"])
    panel = g.agg(emp=("tot_emp", "sum"), w_mean=("w_mean", "sum"), w_median=("w_median", "sum"),
                  n=("occ_code", "size"), n_emp=("tot_emp", "count"),
                  n_mean=("w_mean", "count"), n_median=("w_median", "count")).reset_index()
    panel["a_mean"] = panel["w_mean"] / panel["emp"]
    panel["a_median"] = panel["w_median"] / panel["emp"]      # employment-weighted approximation for hybrids
    panel.loc[panel["n_emp"] < panel["n"], "emp"] = np.nan
    panel.loc[panel["n_mean"] < panel["n"], "a_mean"] = np.nan
    panel.loc[panel["n_median"] < panel["n"], "a_median"] = np.nan
    titles = oews.sort_values("year").groupby("occ_code")["occ_title"].last()
    panel["title"] = panel["unit"].map(titles)
    return panel[["unit", "year", "title", "emp", "a_mean", "a_median"]]


def exposure_scores(oews: pd.DataFrame, raw: Path = RAW) -> pd.DataFrame:
    """Both AIOE indices on harmonized SOC 2018 units (hybrids: 2021-employment-weighted mean of pieces)."""
    xw = pd.read_csv(raw / "crosswalk" / "onet_2010_to_2019.csv")
    xw = pd.DataFrame({"soc2010": xw["O*NET-SOC 2010 Code"].str[:7],
                       "soc2018": xw["O*NET-SOC 2019 Code"].str[:7]}).drop_duplicates()
    lm = pd.read_excel(raw / "lm_aioe.xlsx", sheet_name="LM AIOE")
    lm.columns = ["soc2010", "title2010", "score"]
    gen = pd.read_excel(raw / "aioe_appendix.xlsx", sheet_name="Appendix A")
    gen.columns = ["soc2010", "title2010", "score"]
    emp21 = oews[oews.year == 2021].set_index("occ_code")["tot_emp"]

    out = {}
    for name, src in [("aioe_lm", lm), ("aioe_gen", gen)]:
        s18 = xw.merge(src, on="soc2010").groupby("soc2018")["score"].mean()
        scores = s18.to_dict()
        for unit, parts in OEWS_COMPONENTS.items():
            known = s18.reindex(parts).dropna()
            if len(known):
                scores[unit] = known.mean()
        for unit, kids in HYBRID.items():
            kids = [k for k in kids if k in s18.index]
            if kids:
                w = emp21.reindex(kids).fillna(0)
                scores[unit] = np.average(s18[kids], weights=w) if w.sum() > 0 else s18[kids].mean()
        out[name] = pd.Series(scores)
    return pd.DataFrame(out)


def build_panel(raw: Path = RAW) -> pd.DataFrame:
    oews = pd.concat([load_oews_year(y, raw) for y in YEARS], ignore_index=True)
    panel = harmonize(oews)
    n_years = panel.dropna(subset=["emp"]).groupby("unit")["year"].nunique()
    panel = panel[panel["unit"].isin(n_years[n_years == len(YEARS)].index)].copy()
    panel = panel.join(exposure_scores(oews, raw), on="unit")
    panel["major"] = panel["unit"].str[:2]
    panel["major_name"] = panel["major"].map(MAJOR_GROUPS)
    return panel.sort_values(["unit", "year"]).reset_index(drop=True)


def mb3_wage_adjustment(panel: pd.DataFrame, raw: Path = RAW) -> pd.DataFrame:
    """log(MB3 mean wage / official mean wage) for each unit in May 2019 and 2020.

    The MB3 national mean is the employment-weighted mean over state x sector cells (50 states + DC) that
    report both employment and a mean wage, after mapping post-2020 codes to the panel's hybrid units.
    ``mb3_coverage`` is the share of official employment those cells account for."""
    child_to_unit = {child: unit for unit, kids in HYBRID.items() for child in kids}
    rows = []
    for year in (2019, 2020):
        m = pd.read_csv(raw / "mb3" / f"mb3_{year}_state_sector.csv.gz", dtype=str)
        m = m[~m["area"].str.zfill(2).isin(TERRITORIES)]
        emp, wage = pd.to_numeric(m["tot_emp"], errors="coerce"), pd.to_numeric(m["a_mean"], errors="coerce")
        ok = emp.notna() & wage.notna()
        unit = m["occ_code"].map(child_to_unit).fillna(m["occ_code"])
        g = pd.DataFrame({"unit": unit, "e": emp, "ew": emp * wage})[ok].groupby("unit").sum()
        off = panel[panel["year"] == year].set_index("unit")
        adj = pd.DataFrame({"year": year, "mb3_log_wage_adj": np.log(g["ew"] / g["e"] / off["a_mean"]),
                            "mb3_coverage": g["e"] / off["emp"]}).dropna()
        rows.append(adj.rename_axis("unit").reset_index())
    return pd.concat(rows, ignore_index=True).sort_values(["unit", "year"]).reset_index(drop=True)


def load_panel(path: Path = PROCESSED, mb3_path: Path = MB3_ADJ) -> pd.DataFrame:
    """The processed panel (built by ``scripts/build_panel.py``), with log outcomes added.

    ``mb3_adj`` holds the 2019-20 MB3 wage adjustment: 0 from 2021, and missing for occupations whose
    non-suppressed MB3 cells cover less than ``MB3_MIN_COVERAGE`` of their employment in either year.
    ``Spec(mb3_wages=True)`` adds it to ``log_wage``; ``mb3_sample`` flags the occupations it is defined for."""
    panel = pd.read_csv(path, dtype={"unit": str, "major": str})
    panel["log_emp"] = np.log(panel["emp"])
    panel["log_wage"] = np.log(panel["a_mean"])
    panel["log_wage_median"] = np.log(panel["a_median"])
    if Path(mb3_path).exists():
        adj = pd.read_csv(mb3_path, dtype={"unit": str})
        cov = adj.groupby("unit")["mb3_coverage"].agg(["min", "size"])
        good = cov.index[(cov["min"] >= MB3_MIN_COVERAGE) & (cov["size"] == 2)]
        adj = adj[adj["unit"].isin(good)]
        panel["mb3_sample"] = panel["unit"].isin(good)
        panel = panel.merge(adj[["unit", "year", "mb3_log_wage_adj"]], on=["unit", "year"], how="left")
        panel["mb3_adj"] = np.where(panel["year"] >= 2021, 0.0, panel.pop("mb3_log_wage_adj"))
    return panel
