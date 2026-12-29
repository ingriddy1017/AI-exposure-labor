"""Rebuild data/processed/panel.csv (and the MB3 wage adjustment) from the raw files in data/raw/.  Usage: python scripts/build_panel.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aiexposure.data import MB3_ADJ, PROCESSED, build_panel, mb3_wage_adjustment  # noqa: E402

panel = build_panel()
PROCESSED.parent.mkdir(parents=True, exist_ok=True)
panel.to_csv(PROCESSED, index=False, float_format="%.6f")
n_lm = panel.dropna(subset=["aioe_lm"])["unit"].nunique()
print(f"wrote {PROCESSED}: {len(panel)} rows, {panel.unit.nunique()} occupations ({n_lm} with an LM-AIOE score)")

adj = mb3_wage_adjustment(panel)
adj.to_csv(MB3_ADJ, index=False, float_format="%.6f")
print(f"wrote {MB3_ADJ}: MB3 wage adjustment for {adj[adj.year == 2019].unit.nunique()} units (2019) and "
      f"{adj[adj.year == 2020].unit.nunique()} (2020); median log ratio {adj.mb3_log_wage_adj.median():+.4f}")
