"""Build the occupation-by-year panel from raw BLS OEWS files and the Felten-Raj-Seamans exposure indices.

Pipeline
--------
1. Read the national OEWS file for each May, 2019-2025, keeping detailed (6-digit SOC) occupations.
2. Harmonize SOC codes. In 2019-2020 BLS published 30 "hybrid" codes that combine occupations split
   apart from 2021 on. Later years are aggregated back to the hybrid definition (employment summed,
   wages employment-weighted) so every unit means the same thing in every year.
3. Keep a balanced panel: units with employment reported in all seven years.
4. Attach two exposure scores, both published on SOC 2010 codes and mapped to SOC 2018 with the
   O*NET 2010->2019 crosswalk:
     * ``aioe_lm``  - Language-Modeling AIOE (Felten, Raj & Seamans 2023), exposure to LLMs like ChatGPT
     * ``aioe_gen`` - the original, general AIOE (Felten, Raj & Seamans 2021)
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed" / "panel.csv"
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


def load_panel(path: Path = PROCESSED) -> pd.DataFrame:
    """The processed panel (built by ``scripts/build_panel.py``), with log outcomes added."""
    panel = pd.read_csv(path, dtype={"unit": str, "major": str})
    panel["log_emp"] = np.log(panel["emp"])
    panel["log_wage"] = np.log(panel["a_mean"])
    panel["log_wage_median"] = np.log(panel["a_median"])
    return panel
