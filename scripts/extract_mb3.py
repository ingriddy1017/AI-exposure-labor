"""Shrink BLS's MB3 research workbooks (about 140 MB each) to the small extracts committed in data/raw/mb3/.

Usage:  python scripts/extract_mb3.py <folder with the two downloaded .xlsx files>

BLS publishes May 2019 and May 2020 OEWS research estimates on the MB3 method (the one used officially from
May 2021) only by state x industry. This keeps detailed occupations at the state x NAICS-sector level, with
employment and mean wage, which is all ``aiexposure.data.mb3_wage_adjustment`` needs.
"""
import csv
import gzip
import sys
from pathlib import Path

import openpyxl

OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "mb3"
FILES = {2019: "oes_research_2019_allsectors_MB3_final.xlsx", 2020: "oes_mb3_2020b.xlsx"}
KEEP = ["area", "area_title", "naics", "occ_code", "tot_emp", "a_mean"]


def main(folder: Path) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for year, name in FILES.items():
        rows = openpyxl.load_workbook(folder / name, read_only=True).worksheets[0].iter_rows(values_only=True)
        header = [str(h).lower().replace(" ", "_") for h in next(rows)]
        idx = [header.index(k) for k in KEEP]
        ig, og = header.index("i_group"), header.index("o_group")
        n = 0
        with gzip.open(OUT / f"mb3_{year}_state_sector.csv.gz", "wt", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(KEEP)
            for r in rows:
                if r[ig] == "sector" and r[og] == "detailed":
                    w.writerow([r[i] for i in idx])
                    n += 1
        print(f"{year}: {n} rows -> {OUT / f'mb3_{year}_state_sector.csv.gz'}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
