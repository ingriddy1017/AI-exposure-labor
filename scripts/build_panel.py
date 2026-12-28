"""Rebuild data/processed/panel.csv from the raw files in data/raw/.  Usage: python scripts/build_panel.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aiexposure.data import PROCESSED, build_panel  # noqa: E402

panel = build_panel()
PROCESSED.parent.mkdir(parents=True, exist_ok=True)
panel.to_csv(PROCESSED, index=False, float_format="%.6f")
n_lm = panel.dropna(subset=["aioe_lm"])["unit"].nunique()
print(f"wrote {PROCESSED}: {len(panel)} rows, {panel.unit.nunique()} occupations ({n_lm} with an LM-AIOE score)")
