import pytest

from aiexposure import load_panel
from aiexposure.data import HYBRID, YEARS


@pytest.fixture(scope="module")
def panel():
    return load_panel()


def test_balanced_panel(panel):
    assert panel.groupby("unit")["year"].nunique().eq(len(YEARS)).all()
    assert panel["emp"].notna().all()
    assert panel["unit"].nunique() == 786
    assert panel.dropna(subset=["aioe_lm"])["unit"].nunique() == 736


def test_hybrid_codes_are_continuous(panel):
    """Software developers (a 2019-20 hybrid code) must appear in every year, not vanish in 2021."""
    sw = panel[panel.unit == "15-1256"].set_index("year")["emp"]
    assert len(sw) == 7 and sw.pct_change().abs().max() < 0.15
    assert not panel["unit"].isin([c for kids in HYBRID.values() for c in kids]).any()


def test_exposure_constant_within_unit(panel):
    assert panel.groupby("unit")[["aioe_lm", "aioe_gen"]].nunique().max().max() <= 1


def test_known_exposure_examples(panel):
    s = panel.drop_duplicates("unit").set_index("unit")["aioe_lm"]
    assert s["43-4051"] > s.median()          # customer service representatives: high exposure
    assert s["47-2181"] < s.median()          # roofers: low exposure
